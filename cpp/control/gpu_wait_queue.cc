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

double EffectiveSlackMs(const QueueWaiter& w, double now_ms) noexcept {
  const double dl = SafeDeadlineMs(w);
  if (dl <= 0.0) return std::numeric_limits<double>::infinity();
  return dl - now_ms - FiniteNonNeg(w.est_exec_ms);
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
  const double max_aging_ms = FiniteNonNeg(policy_.max_wait_aging_ms);
  const size_t fifo_idx = FindFifoHead(waiters);

  if (waiters.size() == 1 || policy_.mode == QueueMode::kFcfs) {
    return QueueSelection{waiters[fifo_idx].waiter_id, fifo_idx, false, false,
                          false};
  }

  auto fits_mem = [&](const QueueWaiter& w) noexcept {
    return w.est_mem_bytes <= 0 || w.est_mem_bytes <= live_free_mem_bytes;
  };
  auto is_feasible = [&](const QueueWaiter& w) noexcept {
    return SafeDeadlineMs(w) <= 0.0 || EffectiveSlackMs(w, now_ms) >= 0.0;
  };
  auto is_hard_expired = [&](const QueueWaiter& w) noexcept {
    const double waited = std::max(0.0, now_ms - SafeEnqueueMs(w));
    return max_aging_ms > 0.0 && waited >= 2.0 * max_aging_ms;
  };
  auto bypass_kills_shorter_feasible = [&](const QueueWaiter& w) noexcept {
    const double w_exec = FiniteNonNeg(w.est_exec_ms);
    if (w_exec <= 0.0) return false;
    for (const auto& other : waiters) {
      if (other.waiter_id == w.waiter_id || other.op_priority != w.op_priority) {
        continue;
      }
      const double o_dl = SafeDeadlineMs(other);
      if (!fits_mem(other) || !is_feasible(other) || o_dl <= 0.0) continue;
      const double o_exec = FiniteNonNeg(other.est_exec_ms);
      if (o_exec < w_exec && (now_ms + w_exec + o_exec) > o_dl) return true;
    }
    return false;
  };
  auto is_starving = [&](const QueueWaiter& w) noexcept {
    const double waited = std::max(0.0, now_ms - SafeEnqueueMs(w));
    if (max_aging_ms > 0.0 && waited >= max_aging_ms) return true;
    if (policy_.max_bypasses <= 0 || !is_feasible(w)) return false;
    const bool kills_shorter = bypass_kills_shorter_feasible(w);
    if (fits_mem(w)) {
      return !kills_shorter && (w.bypass_count >= policy_.max_bypasses);
    }
    const int eff_cap = (kills_shorter && policy_.max_bypasses >= 4)
                            ? (2 * policy_.max_bypasses)
                            : policy_.max_bypasses;
    return w.bypass_count >= eff_cap;
  };

  int min_feasible_fit_prio = std::numeric_limits<int>::max();
  for (const auto& w : waiters) {
    if (fits_mem(w) && is_feasible(w)) {
      min_feasible_fit_prio = std::min(min_feasible_fit_prio, w.op_priority);
    }
  }

  // 1. Bounded anti-starvation promotion tier.
  std::vector<size_t> urgent;
  for (size_t i = 0; i < waiters.size(); ++i) {
    const bool feasible_w = is_feasible(waiters[i]);
    const bool allowed_prio =
        feasible_w ? (waiters[i].op_priority <= min_feasible_fit_prio)
                   : (waiters[i].op_priority < min_feasible_fit_prio);
    if (is_hard_expired(waiters[i]) || (is_starving(waiters[i]) && allowed_prio)) {
      urgent.push_back(i);
    }
  }
  if (!urgent.empty()) {
    size_t best = urgent.front();
    for (size_t idx : urgent) {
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

  // 2. Memory-fit tier (0-OOM guard) + 3-bucket Moore-Hodgson EDF/SRPT.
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

    if (best_bucket == 0) {
      auto edf_key = [&](size_t idx) noexcept {
        const auto& w = waiters[idx];
        const double raw_dl = SafeDeadlineMs(w);
        const double dl =
            (raw_dl > 0.0) ? raw_dl : std::numeric_limits<double>::infinity();
        return std::make_tuple(dl, EffectiveSlackMs(w, now_ms),
                               FiniteNonNeg(w.est_exec_ms), SafeEnqueueMs(w),
                               w.waiter_id);
      };
      std::vector<size_t> edf_order = top_group;
      std::sort(edf_order.begin(), edf_order.end(),
                [&](size_t a, size_t b) { return edf_key(a) < edf_key(b); });
      double t_cursor = now_ms;
      bool all_edf_feasible = true;
      for (size_t idx : edf_order) {
        t_cursor += FiniteNonNeg(waiters[idx].est_exec_ms);
        const double dl = SafeDeadlineMs(waiters[idx]);
        if (dl > 0.0 && t_cursor > dl) {
          all_edf_feasible = false;
          break;
        }
      }
      if (all_edf_feasible) {
        chosen = edf_order.front();
      } else {
        auto srpt_key = [&](const QueueWaiter& w) noexcept {
          const double exec_ms = std::max(1.0, FiniteNonNeg(w.est_exec_ms));
          const int64_t exec_tier =
              static_cast<int64_t>(std::min(exec_ms / 250.0, 1e15));
          return std::make_tuple(exec_tier, -std::max(0, w.completed_turns),
                                 exec_ms, EffectiveSlackMs(w, now_ms),
                                 SafeEnqueueMs(w), w.waiter_id);
        };
        chosen = top_group.front();
        for (size_t idx : top_group) {
          if (srpt_key(waiters[idx]) < srpt_key(waiters[chosen])) chosen = idx;
        }
      }
    } else {
      auto fallback_key = [&](const QueueWaiter& w) noexcept {
        const double slack = EffectiveSlackMs(w, now_ms);
        const double exec_ms = FiniteNonNeg(w.est_exec_ms);
        const bool feasible = (best_bucket == 1);
        return std::make_tuple(feasible ? slack : exec_ms,
                               feasible ? exec_ms : -slack, SafeEnqueueMs(w),
                               w.waiter_id);
      };
      chosen = top_group.front();
      for (size_t idx : top_group) {
        if (fallback_key(waiters[idx]) < fallback_key(waiters[chosen])) {
          chosen = idx;
        }
      }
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

  const QueueWaiter chosen = waiters[sel->chosen_index];
  waiters.erase(waiters.begin() + static_cast<std::ptrdiff_t>(sel->chosen_index));

  if (sel->reordered) {
    for (auto& w : waiters) {
      if (IsOlder(w, chosen)) ++w.bypass_count;
    }
  }
  ++stats_.dispatches_total;
  if (sel->reordered) ++stats_.reorders_total;
  if (sel->memory_bypass) ++stats_.memory_bypasses_total;
  if (sel->starvation_promoted) ++stats_.starvation_promotions_total;
  return sel;
}

}  // namespace crossfade::control
