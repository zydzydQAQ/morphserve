#include "morphserve/control/gpu_queue_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace morphserve::control {

namespace {

inline double finite_or(double v, double fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

inline double finite_nonneg(double v) noexcept {
    return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

inline double safe_enqueue_ms(const GpuQueueWaiter& w) noexcept {
    return finite_or(w.enqueue_ms, 0.0);
}

inline double safe_deadline_ms(const GpuQueueWaiter& w) noexcept {
    return (std::isfinite(w.slo_deadline_ms) && w.slo_deadline_ms > 0.0) ? w.slo_deadline_ms : 0.0;
}

double effective_slack_ms(const GpuQueueWaiter& w, double now_ms) noexcept {
    const double dl = safe_deadline_ms(w);
    if (dl <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return dl - now_ms - finite_nonneg(w.est_exec_ms);
}

bool is_older_waiter(const GpuQueueWaiter& a, const GpuQueueWaiter& b) noexcept {
    const double a_enq = safe_enqueue_ms(a);
    const double b_enq = safe_enqueue_ms(b);
    return std::tie(a_enq, a.waiter_id) < std::tie(b_enq, b.waiter_id);
}

size_t find_fifo_head_index(const std::vector<GpuQueueWaiter>& waiters) noexcept {
    size_t best = 0;
    for (size_t i = 1; i < waiters.size(); ++i) {
        if (is_older_waiter(waiters[i], waiters[best])) {
            best = i;
        }
    }
    return best;
}

}  // namespace

nlohmann::json GpuQueueWaiter::to_json() const {
    return {
        {"waiter_id", waiter_id},
        {"enqueue_ms", enqueue_ms},
        {"est_mem_bytes", est_mem_bytes},
        {"est_exec_ms", est_exec_ms},
        {"slo_deadline_ms", slo_deadline_ms},
        {"op_priority", op_priority},
        {"bypass_count", bypass_count},
        {"session_slo_intact", session_slo_intact},
        {"completed_turns", completed_turns},
        {"sunk_compute_ms", sunk_compute_ms},
        {"state_bytes", state_bytes},
        {"src_gpu", src_gpu},
    };
}

GpuQueueWaiter GpuQueueWaiter::from_json(const nlohmann::json& j) {
    GpuQueueWaiter w;
    w.waiter_id = j.value("waiter_id", static_cast<uint64_t>(0));
    w.enqueue_ms = j.value("enqueue_ms", 0.0);
    w.est_mem_bytes = j.value("est_mem_bytes", static_cast<int64_t>(0));
    w.est_exec_ms = j.value("est_exec_ms", 0.0);
    w.slo_deadline_ms = j.value("slo_deadline_ms", 0.0);
    w.op_priority = j.value("op_priority", 1);
    w.bypass_count = j.value("bypass_count", 0);
    w.session_slo_intact = j.value("session_slo_intact", true);
    w.completed_turns = j.value("completed_turns", 0);
    w.sunk_compute_ms = j.value("sunk_compute_ms", 0.0);
    w.state_bytes = j.value("state_bytes", static_cast<int64_t>(0));
    w.src_gpu = j.value("src_gpu", -1);
    return w;
}

nlohmann::json GpuQueuePolicy::to_json() const {
    return {
        {"mode", mode},
        {"max_wait_aging_ms", max_wait_aging_ms},
        {"max_bypasses", max_bypasses},
    };
}

GpuQueuePolicy GpuQueuePolicy::from_json(const nlohmann::json& j) {
    GpuQueuePolicy p;
    p.mode = j.value("mode", "memory_slack");
    p.max_wait_aging_ms = j.value("max_wait_aging_ms", 45000.0);
    p.max_bypasses = j.value("max_bypasses", 5);
    return p;
}

nlohmann::json GpuQueueStats::to_json() const {
    return {
        {"dispatches_total", dispatches_total},
        {"reorders_total", reorders_total},
        {"memory_bypasses_total", memory_bypasses_total},
        {"starvation_promotions_total", starvation_promotions_total},
    };
}

GpuWaitQueueScheduler::GpuWaitQueueScheduler(GpuQueuePolicy policy) : policy_(std::move(policy)) {}

GpuWaitQueueScheduler::GpuWaitQueueScheduler(const GpuWaitQueueScheduler& other) {
    std::lock_guard<std::mutex> lock(other.mu_);
    policy_ = other.policy_;
    stats_ = other.stats_;
}

GpuWaitQueueScheduler& GpuWaitQueueScheduler::operator=(const GpuWaitQueueScheduler& other) {
    if (this != &other) {
        std::scoped_lock lock(mu_, other.mu_);
        policy_ = other.policy_;
        stats_ = other.stats_;
    }
    return *this;
}

GpuWaitQueueScheduler::GpuWaitQueueScheduler(GpuWaitQueueScheduler&& other) noexcept {
    std::lock_guard<std::mutex> lock(other.mu_);
    policy_ = std::move(other.policy_);
    stats_ = other.stats_;
}

GpuWaitQueueScheduler& GpuWaitQueueScheduler::operator=(GpuWaitQueueScheduler&& other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(mu_, other.mu_);
        policy_ = std::move(other.policy_);
        stats_ = other.stats_;
    }
    return *this;
}

GpuQueuePolicy GpuWaitQueueScheduler::policy() const {
    std::lock_guard<std::mutex> lock(mu_);
    return policy_;
}

void GpuWaitQueueScheduler::set_policy(GpuQueuePolicy policy) {
    std::lock_guard<std::mutex> lock(mu_);
    policy_ = std::move(policy);
}

GpuQueueStats GpuWaitQueueScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void GpuWaitQueueScheduler::reset_stats() {
    std::lock_guard<std::mutex> lock(mu_);
    stats_ = GpuQueueStats{};
}

std::optional<GpuQueueSelection> GpuWaitQueueScheduler::peek_next(
    const std::vector<GpuQueueWaiter>& waiters,
    double now_ms,
    int64_t live_free_mem_bytes) const {
    std::lock_guard<std::mutex> lock(mu_);
    return peek_next_locked(waiters, now_ms, live_free_mem_bytes);
}

std::optional<GpuQueueSelection> GpuWaitQueueScheduler::peek_next_locked(
    const std::vector<GpuQueueWaiter>& waiters,
    double raw_now_ms,
    int64_t live_free_mem_bytes) const {
    if (waiters.empty()) {
        return std::nullopt;
    }
    const double now_ms = finite_or(raw_now_ms, 0.0);
    const double max_aging_ms = finite_nonneg(policy_.max_wait_aging_ms);

    const size_t fifo_idx = find_fifo_head_index(waiters);
    if (waiters.size() == 1 || policy_.mode == "fcfs") {
        return GpuQueueSelection{
            waiters[fifo_idx].waiter_id,
            fifo_idx,
            /*reordered=*/false,
            /*memory_bypass=*/false,
            /*starvation_promoted=*/false,
        };
    }

    auto fits_mem = [&](const GpuQueueWaiter& w) noexcept {
        return w.est_mem_bytes <= 0 || w.est_mem_bytes <= live_free_mem_bytes;
    };
    auto is_feasible = [&](const GpuQueueWaiter& w) noexcept {
        return (safe_deadline_ms(w) <= 0.0) || (effective_slack_ms(w, now_ms) >= 0.0);
    };
    auto is_hard_expired_starving = [&](const GpuQueueWaiter& w) noexcept {
        const double waited = std::max(0.0, now_ms - safe_enqueue_ms(w));
        return max_aging_ms > 0.0 && waited >= 2.0 * max_aging_ms;
    };
    auto bypass_kills_shorter_feasible = [&](const GpuQueueWaiter& w) noexcept {
        const double w_exec = finite_nonneg(w.est_exec_ms);
        if (w_exec <= 0.0) {
            return false;
        }
        for (const auto& other : waiters) {
            if (other.waiter_id == w.waiter_id || other.op_priority != w.op_priority) {
                continue;
            }
            const double o_dl = safe_deadline_ms(other);
            if (!fits_mem(other) || !is_feasible(other) || o_dl <= 0.0) {
                continue;
            }
            const double o_exec = finite_nonneg(other.est_exec_ms);
            if (o_exec < w_exec && (now_ms + w_exec + o_exec) > o_dl) {
                return true;
            }
        }
        return false;
    };
    auto is_starving = [&](const GpuQueueWaiter& w) noexcept {
        const double waited = std::max(0.0, now_ms - safe_enqueue_ms(w));
        if (max_aging_ms > 0.0 && waited >= max_aging_ms) {
            return true;
        }
        // Only trigger early bypass-count anti-starvation while the waiter is still SLO-feasible;
        // for memory-fitting heavy turns bypassed by SRPT under tight-SLO overload, do not prematurely
        // kill shorter same-priority feasible waiters before `max_wait_aging_ms`. For memory-exceeding
        // `!fits_mem` waiters under production burst policies (`max_bypasses >= 4`), apply a `2x` bypass
        // buffer when promoting them would murder a shorter fitting feasible waiter, while promoting at
        // `1x max_bypasses` whenever shorter feasible waiters remain safe.
        if (policy_.max_bypasses <= 0 || !is_feasible(w)) {
            return false;
        }
        const bool kills_shorter = bypass_kills_shorter_feasible(w);
        if (fits_mem(w)) {
            return !kills_shorter && (w.bypass_count >= policy_.max_bypasses);
        }
        const int eff_max_byp =
            (kills_shorter && policy_.max_bypasses >= 4) ? (2 * policy_.max_bypasses) : policy_.max_bypasses;
        return w.bypass_count >= eff_max_byp;
    };

    // Never allow a lower-priority starving waiter (e.g. `op_priority=1` DiT) to invert
    // priority over a memory-fitting, SLO-feasible higher-priority waiter (e.g. `op_priority=0` AR),
    // except at the hard 2x aging bound that guarantees unconditional starvation freedom.
    int min_feasible_fit_prio = std::numeric_limits<int>::max();
    for (const auto& w : waiters) {
        if (fits_mem(w) && is_feasible(w)) {
            min_feasible_fit_prio = std::min(min_feasible_fit_prio, w.op_priority);
        }
    }

    // 1. Bounded anti-starvation tier: promote waiters that hit max age or feasible max bypass cap.
    //    - Still-feasible waiters promote at `max_wait_aging_ms` / `max_bypasses` unless a strictly
    //      higher-priority fitting feasible waiter (e.g. `op_priority=0` AR) is present.
    //    - Already-expired waiters (`!is_feasible`) wait for the hard `2 * max_wait_aging_ms` bound
    //      before preempting fresh fitting feasible waiters of equal or higher priority, preventing
    //      45s expired-DiT promotion waves from cascading SLO misses across fresh Bucket-0 sessions.
    std::vector<size_t> urgent;
    for (size_t i = 0; i < waiters.size(); ++i) {
        const bool feasible_w = is_feasible(waiters[i]);
        const bool allowed_prio = feasible_w ? (waiters[i].op_priority <= min_feasible_fit_prio)
                                             : (waiters[i].op_priority < min_feasible_fit_prio);
        if (is_hard_expired_starving(waiters[i]) || (is_starving(waiters[i]) && allowed_prio)) {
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
            const double a_enq = safe_enqueue_ms(a);
            const double b_enq = safe_enqueue_ms(b);
            if (std::tie(a.op_priority, a_fit, a_enq, a.waiter_id) <
                std::tie(b.op_priority, b_fit, b_enq, b.waiter_id)) {
                best = idx;
            }
        }
        const bool reordered = (best != fifo_idx);
        const bool mem_bypass = reordered && !fits_mem(waiters[fifo_idx]) && fits_mem(waiters[best]);
        return GpuQueueSelection{
            waiters[best].waiter_id,
            best,
            reordered,
            mem_bypass,
            /*starvation_promoted=*/true,
        };
    }

    // 2. Memory-fit tier (0-OOM guard): skip waiters whose memory footprint exceeds current HBM headroom.
    std::vector<size_t> fitting;
    fitting.reserve(waiters.size());
    for (size_t i = 0; i < waiters.size(); ++i) {
        if (fits_mem(waiters[i])) {
            fitting.push_back(i);
        }
    }

    size_t chosen = fifo_idx;
    if (!fitting.empty()) {
        auto waiter_bucket = [&](const GpuQueueWaiter& w) noexcept {
            const double slack = effective_slack_ms(w, now_ms);
            const bool feasible = (safe_deadline_ms(w) <= 0.0) || (slack >= 0.0);
            return feasible ? (w.session_slo_intact ? 0 : 1) : 2;
        };

        int best_prio = std::numeric_limits<int>::max();
        int best_bucket = 3;
        for (size_t idx : fitting) {
            const auto& w = waiters[idx];
            const int b = waiter_bucket(w);
            if (std::tie(w.op_priority, b) < std::tie(best_prio, best_bucket)) {
                best_prio = w.op_priority;
                best_bucket = b;
            }
        }

        std::vector<size_t> top_group;
        top_group.reserve(fitting.size());
        for (size_t idx : fitting) {
            const auto& w = waiters[idx];
            if (w.op_priority == best_prio && waiter_bucket(w) == best_bucket) {
                top_group.push_back(idx);
            }
        }

        if (best_bucket == 0) {
            auto edf_key = [&](size_t idx) noexcept {
                const auto& w = waiters[idx];
                const double raw_dl = safe_deadline_ms(w);
                const double dl = (raw_dl > 0.0) ? raw_dl : std::numeric_limits<double>::infinity();
                return std::make_tuple(
                    dl, effective_slack_ms(w, now_ms), finite_nonneg(w.est_exec_ms), safe_enqueue_ms(w), w.waiter_id);
            };
            std::vector<size_t> edf_order = top_group;
            std::sort(edf_order.begin(), edf_order.end(), [&](size_t a, size_t b) {
                return edf_key(a) < edf_key(b);
            });
            double t_cursor = now_ms;
            bool all_edf_feasible = true;
            for (size_t idx : edf_order) {
                const auto& w = waiters[idx];
                t_cursor += finite_nonneg(w.est_exec_ms);
                const double dl = safe_deadline_ms(w);
                if (dl > 0.0 && t_cursor > dl) {
                    all_edf_feasible = false;
                    break;
                }
            }
            if (all_edf_feasible) {
                chosen = edf_order.front();
            } else if (policy_.mode == "session_utility") {
                auto utility_key = [&](const GpuQueueWaiter& w) noexcept {
                    const double exec_ms = std::max(1.0, finite_nonneg(w.est_exec_ms));
                    const double sunk_bonus = std::min(3.0, finite_nonneg(w.sunk_compute_ms) / 15000.0);
                    const double utility =
                        1.0 + 1.5 * static_cast<double>(std::max(0, w.completed_turns)) + sunk_bonus;
                    return std::make_tuple(
                        -(utility / exec_ms), effective_slack_ms(w, now_ms), safe_enqueue_ms(w), w.waiter_id);
                };
                size_t best_util = top_group.front();
                for (size_t idx : top_group) {
                    if (utility_key(waiters[idx]) < utility_key(waiters[best_util])) {
                        best_util = idx;
                    }
                }
                chosen = best_util;
            } else {
                auto srpt_key = [&](const GpuQueueWaiter& w) noexcept {
                    const double exec_ms = std::max(1.0, finite_nonneg(w.est_exec_ms));
                    const double tier_d = std::min(exec_ms / 250.0, 1e15);
                    const int64_t exec_tier = static_cast<int64_t>(tier_d);
                    const int neg_completed = -std::max(0, w.completed_turns);
                    const double slack = effective_slack_ms(w, now_ms);
                    return std::make_tuple(exec_tier, neg_completed, exec_ms, slack, safe_enqueue_ms(w), w.waiter_id);
                };
                size_t best_srpt = top_group.front();
                for (size_t idx : top_group) {
                    if (srpt_key(waiters[idx]) < srpt_key(waiters[best_srpt])) {
                        best_srpt = idx;
                    }
                }
                chosen = best_srpt;
            }
        } else {
            auto fallback_key = [&](const GpuQueueWaiter& w) noexcept {
                const double slack = effective_slack_ms(w, now_ms);
                const bool feasible = (best_bucket == 1);
                const double exec_ms = finite_nonneg(w.est_exec_ms);
                const double primary = feasible ? slack : exec_ms;
                const double secondary = feasible ? exec_ms : -slack;
                return std::make_tuple(primary, secondary, safe_enqueue_ms(w), w.waiter_id);
            };
            chosen = top_group.front();
            for (size_t idx : top_group) {
                if (fallback_key(waiters[idx]) < fallback_key(waiters[chosen])) {
                    chosen = idx;
                }
            }
        }
    } else {
        // Deadlock-free fallback when every waiter exceeds free_mem_bytes: pick smallest footprint
        // (highest chance to succeed after VMM drop-clean / KV swap), tie-breaking by FIFO order.
        chosen = 0;
        for (size_t i = 1; i < waiters.size(); ++i) {
            const auto& a = waiters[i];
            const auto& b = waiters[chosen];
            const double a_enq = safe_enqueue_ms(a);
            const double b_enq = safe_enqueue_ms(b);
            if (std::tie(a.est_mem_bytes, a_enq, a.waiter_id) <
                std::tie(b.est_mem_bytes, b_enq, b.waiter_id)) {
                chosen = i;
            }
        }
    }

    const bool reordered = (chosen != fifo_idx);
    const bool mem_bypass = reordered && !fits_mem(waiters[fifo_idx]) && fits_mem(waiters[chosen]);
    return GpuQueueSelection{
        waiters[chosen].waiter_id,
        chosen,
        reordered,
        mem_bypass,
        /*starvation_promoted=*/false,
    };
}

std::optional<GpuQueueSelection> GpuWaitQueueScheduler::select_and_pop(
    std::vector<GpuQueueWaiter>& waiters,
    double now_ms,
    int64_t live_free_mem_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    auto sel = peek_next_locked(waiters, now_ms, live_free_mem_bytes);
    if (!sel.has_value()) {
        return std::nullopt;
    }

    const GpuQueueWaiter chosen = waiters[sel->chosen_index];
    waiters.erase(waiters.begin() + static_cast<std::ptrdiff_t>(sel->chosen_index));

    // Track bypasses strictly on older waiters that were jumped over.
    if (sel->reordered) {
        for (auto& w : waiters) {
            if (is_older_waiter(w, chosen)) {
                ++w.bypass_count;
            }
        }
    }

    ++stats_.dispatches_total;
    if (sel->reordered) {
        ++stats_.reorders_total;
    }
    if (sel->memory_bypass) {
        ++stats_.memory_bypasses_total;
    }
    if (sel->starvation_promoted) {
        ++stats_.starvation_promotions_total;
    }
    return sel;
}

}  // namespace morphserve::control
