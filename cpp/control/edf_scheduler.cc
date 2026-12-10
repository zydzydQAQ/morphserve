// Copyright 2026 Crossfade Authors.

#include "edf_scheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace crossfade::control {

namespace {

inline double FiniteOr(double v, double fallback) noexcept {
  return std::isfinite(v) ? v : fallback;
}

inline double FiniteNonNegOr(double v, double fallback) noexcept {
  return (std::isfinite(v) && v >= 0.0) ? v : fallback;
}

}  // namespace

EdfScheduler::EdfScheduler(EdfConfig cfg) noexcept
    : num_layers_(std::max(1, cfg.num_layers)),
      tpot_slo_ms_(FiniteNonNegOr(cfg.tpot_slo_ms, 101.4)),
      guard_ms_(FiniteNonNegOr(cfg.guard_ms, 12.0)),
      ema_layer_ms_(FiniteNonNegOr(cfg.init_layer_ms, 10.5)),
      ema_ar_base_ms_(FiniteNonNegOr(cfg.init_ar_step_ms, 51.0)),
      max_microbatch_cap_(std::max(1, cfg.max_microbatch_cap)) {}

void EdfScheduler::SetState(double tpot_slo_ms, double guard_ms,
                            double ema_layer_ms, double ema_ar_step_ms,
                            int max_microbatch_cap) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (std::isfinite(tpot_slo_ms) && tpot_slo_ms >= 0.0) tpot_slo_ms_ = tpot_slo_ms;
  if (std::isfinite(guard_ms) && guard_ms >= 0.0) guard_ms_ = guard_ms;
  if (std::isfinite(ema_layer_ms) && ema_layer_ms >= 0.0) ema_layer_ms_ = ema_layer_ms;
  if (std::isfinite(ema_ar_step_ms) && ema_ar_step_ms >= 0.0) {
    ema_ar_base_ms_ = ema_ar_step_ms;
  }
  if (max_microbatch_cap > 0) max_microbatch_cap_ = max_microbatch_cap;
}

void EdfScheduler::GetEmas(double* out_ema_layer_ms,
                           double* out_ema_ar_step_ms) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (out_ema_layer_ms) *out_ema_layer_ms = ema_layer_ms_;
  if (out_ema_ar_step_ms) *out_ema_ar_step_ms = ema_ar_base_ms_;
}

double EdfScheduler::PredictedArStepMsLocked(int batch_width) const noexcept {
  const int extra = std::max(0, batch_width - 1);
  return ema_ar_base_ms_ + ema_ar_per_extra_ms_ * static_cast<double>(extra);
}

double EdfScheduler::PredictedArStepMs(int batch_width) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return PredictedArStepMsLocked(batch_width);
}

int EdfScheduler::AdaptiveChunkLayersLocked(
    double override_tpot_slo_ms, int active_batch_width) const noexcept {
  const double slo =
      (std::isfinite(override_tpot_slo_ms) && override_tpot_slo_ms > 0.0)
          ? override_tpot_slo_ms
          : tpot_slo_ms_;
  const double budget_ms =
      std::max(0.0, slo - PredictedArStepMsLocked(active_batch_width) - guard_ms_);
  if (!std::isfinite(ema_layer_ms_) || ema_layer_ms_ <= 0.0) return 1;
  const double ratio = budget_ms / ema_layer_ms_;
  if (!std::isfinite(ratio) || ratio >= static_cast<double>(num_layers_)) {
    return num_layers_;
  }
  return std::max(1, std::min(num_layers_, static_cast<int>(std::floor(ratio))));
}

int EdfScheduler::AdaptiveChunkLayers(double override_tpot_slo_ms,
                                      int active_batch_width) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return AdaptiveChunkLayersLocked(override_tpot_slo_ms, active_batch_width);
}

PreemptionQuantum EdfScheduler::SelectQuantumTier(
    double override_tpot_slo_ms, int active_batch_width, double layer_ms,
    double cfg_branch_ms, double sublayer_ms) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  const double slo =
      (std::isfinite(override_tpot_slo_ms) && override_tpot_slo_ms > 0.0)
          ? override_tpot_slo_ms
          : tpot_slo_ms_;
  const double budget_ms =
      slo - PredictedArStepMsLocked(active_batch_width) - guard_ms_;
  const double q_layer =
      (std::isfinite(layer_ms) && layer_ms > 0.0) ? layer_ms : ema_layer_ms_;
  if (q_layer <= budget_ms) return PreemptionQuantum::kLayer;
  if (std::isfinite(cfg_branch_ms) && cfg_branch_ms > 0.0 &&
      cfg_branch_ms <= budget_ms) {
    return PreemptionQuantum::kCfgBranch;
  }
  if (std::isfinite(sublayer_ms) && sublayer_ms > 0.0) {
    return PreemptionQuantum::kSubLayer;
  }
  return (std::isfinite(cfg_branch_ms) && cfg_branch_ms > 0.0)
             ? PreemptionQuantum::kCfgBranch
             : PreemptionQuantum::kLayer;
}

double EdfScheduler::CoalesceWindowMsLocked(int cand_batch_width) const noexcept {
  const int width = std::max(1, cand_batch_width);
  const int k_eff = std::max(1, AdaptiveChunkLayersLocked(-1.0, width));
  return PredictedArStepMsLocked(width) +
         static_cast<double>(k_eff) * ema_layer_ms_ + guard_ms_;
}

double EdfScheduler::CoalesceWindowMs(int cand_batch_width) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return CoalesceWindowMsLocked(cand_batch_width);
}

double EdfScheduler::RecordLayerSample(double layer_dt_ms) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (std::isfinite(layer_dt_ms) && layer_dt_ms >= 0.0) {
    ema_layer_ms_ = 0.7 * ema_layer_ms_ + 0.3 * layer_dt_ms;
  }
  return ema_layer_ms_;
}

double EdfScheduler::RecordArBatchSample(double batch_dt_ms,
                                         int batch_width) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (!std::isfinite(batch_dt_ms) || batch_dt_ms < 0.0) {
    return PredictedArStepMsLocked(batch_width);
  }
  if (batch_width <= 1) {
    ema_ar_base_ms_ = 0.5 * ema_ar_base_ms_ + 0.5 * batch_dt_ms;
    return ema_ar_base_ms_;
  }
  const double extra = static_cast<double>(batch_width - 1);
  const double prev_per_extra = ema_ar_per_extra_ms_;
  const double obs = std::clamp((batch_dt_ms - ema_ar_base_ms_) / extra, 0.0, 25.0);
  ema_ar_per_extra_ms_ = 0.7 * ema_ar_per_extra_ms_ + 0.3 * obs;
  const double implied_base = std::max(0.5, batch_dt_ms - prev_per_extra * extra);
  ema_ar_base_ms_ = 0.85 * ema_ar_base_ms_ + 0.15 * implied_base;
  return PredictedArStepMsLocked(batch_width);
}

bool EdfScheduler::ShouldYield(double now_s, double earliest_deadline_s,
                               double next_unit_ms,
                               int active_batch_width) const noexcept {
  if (!std::isfinite(now_s) || std::isnan(earliest_deadline_s)) return false;
  if (std::isinf(earliest_deadline_s)) return earliest_deadline_s < 0.0;
  const double safe_unit_ms = FiniteNonNegOr(next_unit_ms, 0.0);
  std::lock_guard<std::mutex> lock(mu_);
  const double predicted_finish_ms =
      (now_s - earliest_deadline_s) * 1000.0 + safe_unit_ms +
      PredictedArStepMsLocked(active_batch_width) + guard_ms_;
  return predicted_finish_ms >= 0.0;
}

void EdfScheduler::SelectMicrobatch(
    double now_s, const double* deadlines_s, size_t num_tasks,
    bool force_all_urgent, std::vector<size_t>* out_due_indices,
    std::vector<size_t>* out_deferred_indices) const {
  if (out_due_indices) out_due_indices->clear();
  if (out_deferred_indices) out_deferred_indices->clear();
  if (num_tasks == 0 || deadlines_s == nullptr) return;

  const double safe_now = FiniteOr(now_s, 0.0);
  auto norm_dl = [](double d) noexcept {
    return std::isnan(d) ? std::numeric_limits<double>::infinity() : d;
  };
  std::vector<size_t> ordered(num_tasks);
  std::iota(ordered.begin(), ordered.end(), 0);
  std::stable_sort(ordered.begin(), ordered.end(), [&](size_t a, size_t b) {
    return norm_dl(deadlines_s[a]) < norm_dl(deadlines_s[b]);
  });

  std::lock_guard<std::mutex> lock(mu_);
  const size_t max_serve = static_cast<size_t>(std::max(1, max_microbatch_cap_));
  const double earliest_slack_ms = (norm_dl(deadlines_s[ordered[0]]) - safe_now) * 1000.0;
  const bool earliest_feasible_solo = (earliest_slack_ms >= PredictedArStepMsLocked(1));

  size_t due_count = 0;
  for (size_t rank = 0; rank < ordered.size(); ++rank) {
    const size_t idx = ordered[rank];
    const double slack_ms = (norm_dl(deadlines_s[idx]) - safe_now) * 1000.0;
    if (force_all_urgent || rank == 0) {
      if (out_due_indices) out_due_indices->push_back(idx);
      ++due_count;
      continue;
    }
    if (due_count >= max_serve) {
      if (out_deferred_indices) out_deferred_indices->push_back(idx);
      continue;
    }
    const int cand_width = static_cast<int>(due_count) + 1;
    const double pred_cand_ms = PredictedArStepMsLocked(cand_width);
    const double w_coal_ms = CoalesceWindowMsLocked(cand_width);
    const bool breaks_leader =
        earliest_feasible_solo && (pred_cand_ms > earliest_slack_ms);
    if (slack_ms <= w_coal_ms && !breaks_leader) {
      if (out_due_indices) out_due_indices->push_back(idx);
      ++due_count;
    } else {
      if (out_deferred_indices) out_deferred_indices->push_back(idx);
    }
  }
}

}  // namespace crossfade::control
