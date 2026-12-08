#include "morphserve/control/preempt_edf.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace morphserve::control {

namespace {

inline double finite_or(double v, double fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

inline double finite_nonneg_or(double v, double fallback) noexcept {
    return (std::isfinite(v) && v >= 0.0) ? v : fallback;
}

}  // namespace

PreemptEdfController::PreemptEdfController(
    int num_layers,
    double tpot_slo_ms,
    double guard_ms,
    double init_layer_ms,
    double init_ar_step_ms,
    int max_microbatch_cap) noexcept
    : num_layers_(std::max(1, num_layers)),
      tpot_slo_ms_(finite_nonneg_or(tpot_slo_ms, 101.4)),
      guard_ms_(finite_nonneg_or(guard_ms, 12.0)),
      ema_layer_ms_(finite_nonneg_or(init_layer_ms, 10.5)),
      ema_ar_base_ms_(finite_nonneg_or(init_ar_step_ms, 51.0)),
      ema_ar_per_extra_ms_(3.5),
      max_microbatch_cap_(std::max(1, max_microbatch_cap)) {}

PreemptEdfController::PreemptEdfController(const PreemptEdfController& other) noexcept {
    std::lock_guard<std::mutex> lock(other.mu_);
    num_layers_ = other.num_layers_;
    tpot_slo_ms_ = other.tpot_slo_ms_;
    guard_ms_ = other.guard_ms_;
    ema_layer_ms_ = other.ema_layer_ms_;
    ema_ar_base_ms_ = other.ema_ar_base_ms_;
    ema_ar_per_extra_ms_ = other.ema_ar_per_extra_ms_;
    max_microbatch_cap_ = other.max_microbatch_cap_;
}

PreemptEdfController& PreemptEdfController::operator=(const PreemptEdfController& other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(mu_, other.mu_);
        num_layers_ = other.num_layers_;
        tpot_slo_ms_ = other.tpot_slo_ms_;
        guard_ms_ = other.guard_ms_;
        ema_layer_ms_ = other.ema_layer_ms_;
        ema_ar_base_ms_ = other.ema_ar_base_ms_;
        ema_ar_per_extra_ms_ = other.ema_ar_per_extra_ms_;
        max_microbatch_cap_ = other.max_microbatch_cap_;
    }
    return *this;
}

PreemptEdfController::PreemptEdfController(PreemptEdfController&& other) noexcept {
    std::lock_guard<std::mutex> lock(other.mu_);
    num_layers_ = other.num_layers_;
    tpot_slo_ms_ = other.tpot_slo_ms_;
    guard_ms_ = other.guard_ms_;
    ema_layer_ms_ = other.ema_layer_ms_;
    ema_ar_base_ms_ = other.ema_ar_base_ms_;
    ema_ar_per_extra_ms_ = other.ema_ar_per_extra_ms_;
    max_microbatch_cap_ = other.max_microbatch_cap_;
}

PreemptEdfController& PreemptEdfController::operator=(PreemptEdfController&& other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(mu_, other.mu_);
        num_layers_ = other.num_layers_;
        tpot_slo_ms_ = other.tpot_slo_ms_;
        guard_ms_ = other.guard_ms_;
        ema_layer_ms_ = other.ema_layer_ms_;
        ema_ar_base_ms_ = other.ema_ar_base_ms_;
        ema_ar_per_extra_ms_ = other.ema_ar_per_extra_ms_;
        max_microbatch_cap_ = other.max_microbatch_cap_;
    }
    return *this;
}

int PreemptEdfController::num_layers() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return num_layers_;
}
double PreemptEdfController::tpot_slo_ms() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return tpot_slo_ms_;
}
double PreemptEdfController::guard_ms() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return guard_ms_;
}
double PreemptEdfController::ema_layer_ms() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ema_layer_ms_;
}
double PreemptEdfController::ema_ar_step_ms() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ema_ar_base_ms_;
}
double PreemptEdfController::ema_ar_per_extra_ms() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return ema_ar_per_extra_ms_;
}
int PreemptEdfController::max_microbatch_cap() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return max_microbatch_cap_;
}

void PreemptEdfController::set_tpot_slo_ms(double v) noexcept {
    if (!std::isfinite(v) || v < 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    tpot_slo_ms_ = v;
}

void PreemptEdfController::set_guard_ms(double v) noexcept {
    if (!std::isfinite(v) || v < 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    guard_ms_ = v;
}

void PreemptEdfController::set_ema_layer_ms(double v) noexcept {
    if (!std::isfinite(v) || v < 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    ema_layer_ms_ = v;
}

void PreemptEdfController::set_ema_ar_step_ms(double v) noexcept {
    if (!std::isfinite(v) || v < 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    ema_ar_base_ms_ = v;
}

void PreemptEdfController::set_ema_ar_per_extra_ms(double v) noexcept {
    if (!std::isfinite(v)) return;
    std::lock_guard<std::mutex> lock(mu_);
    ema_ar_per_extra_ms_ = std::clamp(v, 0.0, 25.0);
}

void PreemptEdfController::set_max_microbatch_cap(int v) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    max_microbatch_cap_ = std::max(1, v);
}

double PreemptEdfController::predicted_ar_step_ms_locked(int batch_width) const noexcept {
    const int extra = std::max(0, batch_width - 1);
    return ema_ar_base_ms_ + ema_ar_per_extra_ms_ * static_cast<double>(extra);
}

double PreemptEdfController::predicted_ar_step_ms(int batch_width) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return predicted_ar_step_ms_locked(batch_width);
}

double PreemptEdfController::coalesce_window_ms_locked(int cand_batch_width) const noexcept {
    const int width = std::max(1, cand_batch_width);
    const int k_eff = std::max(1, compute_adaptive_chunk_layers_locked(-1.0, width));
    return predicted_ar_step_ms_locked(width) + static_cast<double>(k_eff) * ema_layer_ms_ + guard_ms_;
}

double PreemptEdfController::coalesce_window_ms(int cand_batch_width) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return coalesce_window_ms_locked(cand_batch_width);
}

int PreemptEdfController::compute_adaptive_chunk_layers_locked(
    double override_tpot_slo_ms,
    int active_batch_width) const noexcept {
    const double slo =
        (std::isfinite(override_tpot_slo_ms) && override_tpot_slo_ms > 0.0) ? override_tpot_slo_ms : tpot_slo_ms_;
    const double budget_ms = std::max(0.0, slo - predicted_ar_step_ms_locked(active_batch_width) - guard_ms_);
    if (!std::isfinite(ema_layer_ms_) || ema_layer_ms_ <= 0.0) {
        return 1;
    }
    const double ratio = budget_ms / ema_layer_ms_;
    if (!std::isfinite(ratio) || ratio >= static_cast<double>(num_layers_)) {
        return num_layers_;
    }
    const int k = static_cast<int>(std::floor(std::max(0.0, ratio)));
    return std::max(1, std::min(num_layers_, k));
}

int PreemptEdfController::compute_adaptive_chunk_layers(
    double override_tpot_slo_ms,
    int active_batch_width) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return compute_adaptive_chunk_layers_locked(override_tpot_slo_ms, active_batch_width);
}

double PreemptEdfController::record_layer_sample(double layer_dt_ms) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!std::isfinite(layer_dt_ms) || layer_dt_ms < 0.0) {
        return ema_layer_ms_;
    }
    ema_layer_ms_ = 0.7 * ema_layer_ms_ + 0.3 * layer_dt_ms;
    return ema_layer_ms_;
}

double PreemptEdfController::record_ar_batch_sample(double batch_dt_ms) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return record_ar_batch_sample_width_locked(batch_dt_ms, 1);
}

double PreemptEdfController::record_ar_batch_sample_width_locked(double batch_dt_ms, int batch_width) noexcept {
    if (!std::isfinite(batch_dt_ms) || batch_dt_ms < 0.0) {
        return predicted_ar_step_ms_locked(batch_width);
    }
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
    return predicted_ar_step_ms_locked(batch_width);
}

double PreemptEdfController::record_ar_batch_sample_width(double batch_dt_ms, int batch_width) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return record_ar_batch_sample_width_locked(batch_dt_ms, batch_width);
}

bool PreemptEdfController::should_yield_now(
    double now_s,
    double earliest_deadline_s,
    double next_unit_ms,
    int active_batch_width) const noexcept {
    if (!std::isfinite(now_s) || std::isnan(earliest_deadline_s)) {
        return false;
    }
    if (std::isinf(earliest_deadline_s)) {
        return earliest_deadline_s < 0.0;
    }
    const double safe_unit_ms = finite_nonneg_or(next_unit_ms, 0.0);
    std::lock_guard<std::mutex> lock(mu_);
    const double predicted_finish_ms =
        (now_s - earliest_deadline_s) * 1000.0 + safe_unit_ms + predicted_ar_step_ms_locked(active_batch_width) + guard_ms_;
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
    const double safe_now = finite_or(now_s, 0.0);
    auto norm_dl = [](double d) noexcept -> double {
        return std::isnan(d) ? std::numeric_limits<double>::infinity() : d;
    };
    std::vector<size_t> ordered(num_tasks);
    std::iota(ordered.begin(), ordered.end(), 0);
    std::stable_sort(ordered.begin(), ordered.end(), [&](size_t a, size_t b) {
        return norm_dl(deadlines_s[a]) < norm_dl(deadlines_s[b]);
    });

    std::lock_guard<std::mutex> lock(mu_);
    const size_t max_serve = static_cast<size_t>(std::max(1, max_microbatch_cap_));
    const double earliest_dl = norm_dl(deadlines_s[ordered[0]]);
    const double earliest_slack_ms = (earliest_dl - safe_now) * 1000.0;
    const bool earliest_feasible_solo = (earliest_slack_ms >= predicted_ar_step_ms_locked(1));
    for (size_t rank_idx = 0; rank_idx < ordered.size(); ++rank_idx) {
        const size_t orig_idx = ordered[rank_idx];
        const double dl = norm_dl(deadlines_s[orig_idx]);
        const double slack_ms = (dl - safe_now) * 1000.0;
        if (force_all_urgent || rank_idx == 0) {
            out_due_indices.push_back(orig_idx);
            continue;
        }
        if (out_due_indices.size() >= max_serve) {
            out_deferred_indices.push_back(orig_idx);
            continue;
        }
        const int cand_width = static_cast<int>(out_due_indices.size()) + 1;
        const double pred_cand_ms = predicted_ar_step_ms_locked(cand_width);
        // Eq. (4) non-vacuous coalescing window: w_coal(B, k) = t_ar(B) + k_eff * t_lay + t_grd < D_ar.
        const double w_coal_ms = coalesce_window_ms_locked(cand_width);
        const bool breaks_leader = earliest_feasible_solo && (pred_cand_ms > earliest_slack_ms);
        if (slack_ms <= w_coal_ms && !breaks_leader) {
            out_due_indices.push_back(orig_idx);
        } else {
            out_deferred_indices.push_back(orig_idx);
        }
    }
}

}  // namespace morphserve::control
