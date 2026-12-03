#include "morphserve/control/preempt_edf.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace morphserve::control {

PreemptEdfController::PreemptEdfController(
    int num_layers,
    double tpot_slo_ms,
    double guard_ms,
    double init_layer_ms,
    double init_ar_step_ms,
    int max_microbatch_cap) noexcept
    : num_layers_(std::max(1, num_layers)),
      tpot_slo_ms_(tpot_slo_ms),
      guard_ms_(guard_ms),
      ema_layer_ms_(init_layer_ms),
      ema_ar_base_ms_(init_ar_step_ms),
      ema_ar_per_extra_ms_(3.5),
      max_microbatch_cap_(std::max(1, max_microbatch_cap)) {}

void PreemptEdfController::set_ema_ar_per_extra_ms(double v) noexcept {
    ema_ar_per_extra_ms_ = std::clamp(v, 0.0, 25.0);
}

void PreemptEdfController::set_max_microbatch_cap(int v) noexcept {
    max_microbatch_cap_ = std::max(1, v);
}

double PreemptEdfController::predicted_ar_step_ms(int batch_width) const noexcept {
    const int extra = std::max(0, batch_width - 1);
    return ema_ar_base_ms_ + ema_ar_per_extra_ms_ * static_cast<double>(extra);
}

double PreemptEdfController::coalesce_window_ms(int cand_batch_width) const noexcept {
    const int width = std::max(1, cand_batch_width);
    const int k_eff = std::max(1, compute_adaptive_chunk_layers(-1.0, width));
    return predicted_ar_step_ms(width) + static_cast<double>(k_eff) * ema_layer_ms_ + guard_ms_;
}

int PreemptEdfController::compute_adaptive_chunk_layers(
    double override_tpot_slo_ms,
    int active_batch_width) const noexcept {
    const double slo = (override_tpot_slo_ms > 0.0) ? override_tpot_slo_ms : tpot_slo_ms_;
    const double budget_ms = std::max(0.0, slo - predicted_ar_step_ms(active_batch_width) - guard_ms_);
    if (ema_layer_ms_ <= 0.0) {
        return 1;
    }
    const int k = static_cast<int>(std::floor(budget_ms / ema_layer_ms_));
    return std::max(1, std::min(num_layers_, k));
}

double PreemptEdfController::record_layer_sample(double layer_dt_ms) noexcept {
    ema_layer_ms_ = 0.7 * ema_layer_ms_ + 0.3 * layer_dt_ms;
    return ema_layer_ms_;
}

double PreemptEdfController::record_ar_batch_sample(double batch_dt_ms) noexcept {
    return record_ar_batch_sample_width(batch_dt_ms, 1);
}

double PreemptEdfController::record_ar_batch_sample_width(double batch_dt_ms, int batch_width) noexcept {
    if (batch_width <= 1) {
        ema_ar_base_ms_ = 0.5 * ema_ar_base_ms_ + 0.5 * batch_dt_ms;
        return ema_ar_base_ms_;
    }
    const double extra = static_cast<double>(batch_width - 1);
    const double prev_per_extra = ema_ar_per_extra_ms_;
    const double per_extra_obs = std::clamp((batch_dt_ms - ema_ar_base_ms_) / extra, 0.0, 25.0);
    ema_ar_per_extra_ms_ = 0.7 * ema_ar_per_extra_ms_ + 0.3 * per_extra_obs;
    const double implied_base = std::max(0.5, batch_dt_ms - prev_per_extra * extra);
    ema_ar_base_ms_ = 0.85 * ema_ar_base_ms_ + 0.15 * implied_base;
    return predicted_ar_step_ms(batch_width);
}

bool PreemptEdfController::should_yield_now(
    double now_s,
    double earliest_deadline_s,
    double next_unit_ms,
    int active_batch_width) const noexcept {
    const double predicted_finish_ms =
        (now_s - earliest_deadline_s) * 1000.0 + next_unit_ms + predicted_ar_step_ms(active_batch_width) + guard_ms_;
    return predicted_finish_ms >= 0.0;
}

void PreemptEdfController::select_edf_microbatch(
    double now_s,
    const double* deadlines_s,
    size_t num_tasks,
    bool force_all_urgent,
    std::vector<size_t>& out_due_indices,
    std::vector<size_t>& out_deferred_indices) const {
    out_due_indices.clear();
    out_deferred_indices.clear();
    if (num_tasks == 0 || deadlines_s == nullptr) {
        return;
    }
    std::vector<size_t> ordered(num_tasks);
    std::iota(ordered.begin(), ordered.end(), 0);
    std::stable_sort(ordered.begin(), ordered.end(), [&](size_t a, size_t b) {
        return deadlines_s[a] < deadlines_s[b];
    });

    const size_t max_serve = static_cast<size_t>(std::max(1, max_microbatch_cap_));
    const double earliest_slack_ms = (deadlines_s[ordered[0]] - now_s) * 1000.0;
    const bool earliest_feasible_solo = (earliest_slack_ms >= predicted_ar_step_ms(1));
    for (size_t rank_idx = 0; rank_idx < ordered.size(); ++rank_idx) {
        const size_t orig_idx = ordered[rank_idx];
        const double slack_ms = (deadlines_s[orig_idx] - now_s) * 1000.0;
        if (force_all_urgent || rank_idx == 0) {
            out_due_indices.push_back(orig_idx);
            continue;
        }
        if (out_due_indices.size() >= max_serve) {
            out_deferred_indices.push_back(orig_idx);
            continue;
        }
        const int cand_width = static_cast<int>(out_due_indices.size()) + 1;
        const double pred_cand_ms = predicted_ar_step_ms(cand_width);
        // Eq. (4) non-vacuous coalescing window: w_coal(B, k) = t_ar(B) + k_eff * t_lay + t_grd < D_ar.
        const double w_coal_ms = coalesce_window_ms(cand_width);
        const bool breaks_leader = earliest_feasible_solo && (pred_cand_ms > earliest_slack_ms);
        if (slack_ms <= w_coal_ms && !breaks_leader) {
            out_due_indices.push_back(orig_idx);
        } else {
            out_deferred_indices.push_back(orig_idx);
        }
    }
}

}  // namespace morphserve::control
