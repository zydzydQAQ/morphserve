#include "morphserve/control/gpu_queue_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace morphserve::control {

namespace {

double effective_slack_ms(const GpuQueueWaiter& w, double now_ms) noexcept {
    if (w.slo_deadline_ms <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return w.slo_deadline_ms - now_ms - std::max(0.0, w.est_exec_ms);
}

bool is_older_waiter(const GpuQueueWaiter& a, const GpuQueueWaiter& b) noexcept {
    return std::tie(a.enqueue_ms, a.waiter_id) < std::tie(b.enqueue_ms, b.waiter_id);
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

std::optional<GpuQueueSelection> GpuWaitQueueScheduler::peek_next(
    const std::vector<GpuQueueWaiter>& waiters,
    double now_ms,
    int64_t live_free_mem_bytes) const {
    if (waiters.empty()) {
        return std::nullopt;
    }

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
        return (w.slo_deadline_ms <= 0.0) || (effective_slack_ms(w, now_ms) >= 0.0);
    };
    auto is_hard_expired_starving = [&](const GpuQueueWaiter& w) noexcept {
        const double waited = std::max(0.0, now_ms - w.enqueue_ms);
        return policy_.max_wait_aging_ms > 0.0 && waited >= 2.0 * policy_.max_wait_aging_ms;
    };
    auto bypass_kills_shorter_feasible = [&](const GpuQueueWaiter& w) noexcept {
        const double w_exec = std::max(0.0, w.est_exec_ms);
        if (w_exec <= 0.0) {
            return false;
        }
        for (const auto& other : waiters) {
            if (other.waiter_id == w.waiter_id || other.op_priority != w.op_priority) {
                continue;
            }
            if (!fits_mem(other) || !is_feasible(other) || other.slo_deadline_ms <= 0.0) {
                continue;
            }
            const double o_exec = std::max(0.0, other.est_exec_ms);
            if (o_exec < w_exec && (now_ms + w_exec + o_exec) > other.slo_deadline_ms) {
                return true;
            }
        }
        return false;
    };
    auto is_starving = [&](const GpuQueueWaiter& w) noexcept {
        const double waited = std::max(0.0, now_ms - w.enqueue_ms);
        if (policy_.max_wait_aging_ms > 0.0 && waited >= policy_.max_wait_aging_ms) {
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
            if (std::tie(a.op_priority, a_fit, a.enqueue_ms, a.waiter_id) <
                std::tie(b.op_priority, b_fit, b.enqueue_ms, b.waiter_id)) {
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
        // Causal Moore-Hodgson Current-Turn SRPT + Joint EDF-Feasibility Admission:
        // Partition fitting waiters into 3 causal buckets (zero future-turn lookahead):
        //   0: SLO-feasible (`slack >= 0` or unprioritized) AND `session_slo_intact` (prior turns met SLO)
        //      - When all Bucket-0 waiters are jointly EDF-feasible (Liu-Layland / Jackson), dispatch
        //        earliest deadline (EDF) so every feasible waiter finishes on time.
        //      - Under true overload (`!all_edf_feasible`), dispatch pure causal current-turn SRPT
        //        (`est_exec_ms` ascending, tie-breaking by tightest feasible slack, then FIFO `enqueue_ms`)
        //        so short 512px/prep turns complete per GPU-second instead of collapsing behind heavy 1024px turns.
        //   1: SLO-feasible (`slack >= 0`) with prior turn SLO missed (`!session_slo_intact`; tightest slack EDF)
        //   2: Already-expired (`slack < 0`), ordered by SRPT (`est_exec_ms` ascending).
        auto waiter_bucket = [&](const GpuQueueWaiter& w) noexcept {
            const double slack = effective_slack_ms(w, now_ms);
            const bool feasible = (w.slo_deadline_ms <= 0.0) || (slack >= 0.0);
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
            // Exact Moore-Hodgson Joint EDF-Feasibility Admission + Causal Current-Turn SRPT:
            //   1. Test whether ALL Bucket-0 waiters can finish within their SLO deadlines in EDF
            //      order (Jackson / Liu-Layland theorem). Under non-overload, `all_edf_feasible == true`
            //      so EDF dispatches the tightest-deadline waiter and finishes all Bucket-0 turns on time.
            //   2. Under true overload (`all_edf_feasible == false`), dispatch pure current-turn SRPT
            //      ordered strictly by causal `(est_exec_ms, slack, enqueue_ms, waiter_id)`.
            auto edf_key = [&](size_t idx) noexcept {
                const auto& w = waiters[idx];
                const double dl =
                    (w.slo_deadline_ms > 0.0) ? w.slo_deadline_ms : std::numeric_limits<double>::infinity();
                return std::make_tuple(dl, effective_slack_ms(w, now_ms), std::max(0.0, w.est_exec_ms), w.enqueue_ms, w.waiter_id);
            };
            std::vector<size_t> edf_order = top_group;
            std::sort(edf_order.begin(), edf_order.end(), [&](size_t a, size_t b) {
                return edf_key(a) < edf_key(b);
            });
            double t_cursor = now_ms;
            bool all_edf_feasible = true;
            for (size_t idx : edf_order) {
                const auto& w = waiters[idx];
                t_cursor += std::max(0.0, w.est_exec_ms);
                if (w.slo_deadline_ms > 0.0 && t_cursor > w.slo_deadline_ms) {
                    all_edf_feasible = false;
                    break;
                }
            }
            if (all_edf_feasible) {
                chosen = edf_order.front();
            } else if (policy_.mode == "session_utility") {
                // Innovation 4 (MorphServe-only): under Bucket-0 overload, rank intact waiters by
                // strictly causal Session-Utility Density `utility(completed_turns, sunk_compute_ms) / est_exec_ms`.
                auto utility_key = [&](const GpuQueueWaiter& w) noexcept {
                    const double exec_ms = std::max(1.0, w.est_exec_ms);
                    const double sunk_bonus = std::min(3.0, std::max(0.0, w.sunk_compute_ms) / 15000.0);
                    const double utility =
                        1.0 + 1.5 * static_cast<double>(std::max(0, w.completed_turns)) + sunk_bonus;
                    return std::make_tuple(-(utility / exec_ms), effective_slack_ms(w, now_ms), w.enqueue_ms, w.waiter_id);
                };
                size_t best_util = top_group.front();
                for (size_t idx : top_group) {
                    if (utility_key(waiters[idx]) < utility_key(waiters[best_util])) {
                        best_util = idx;
                    }
                }
                chosen = best_util;
            } else {
                // Under true overload, prioritize shortest current-turn duration tier (`250 ms` buckets,
                // e.g. 512px before 1024px), then higher causal `completed_turns` so nearly-finished
                // intact multi-turn sessions lock in Session SLO at zero Turn-SLO cost, then exact
                // `est_exec_ms`, tightest feasible slack, and FIFO arrival (`enqueue_ms`, `waiter_id`).
                auto srpt_key = [&](const GpuQueueWaiter& w) noexcept {
                    const double exec_ms = std::max(1.0, w.est_exec_ms);
                    const int64_t exec_tier = static_cast<int64_t>(exec_ms / 250.0);
                    const int neg_completed = -std::max(0, w.completed_turns);
                    const double slack = effective_slack_ms(w, now_ms);
                    return std::make_tuple(exec_tier, neg_completed, exec_ms, slack, w.enqueue_ms, w.waiter_id);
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
                const double primary = feasible ? slack : std::max(0.0, w.est_exec_ms);
                const double secondary = feasible ? std::max(0.0, w.est_exec_ms) : -slack;
                return std::make_tuple(primary, secondary, w.enqueue_ms, w.waiter_id);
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
            if (std::tie(a.est_mem_bytes, a.enqueue_ms, a.waiter_id) <
                std::tie(b.est_mem_bytes, b.enqueue_ms, b.waiter_id)) {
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
    auto sel = peek_next(waiters, now_ms, live_free_mem_bytes);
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
