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
      hard_batch_cap_(cfg.hard_batch_cap > 0 ? cfg.hard_batch_cap : 0) {}

int EdfScheduler::SegmentIndex(SegmentKind kind) noexcept {
  const int raw = static_cast<int>(kind);
  return (raw >= 0 && raw < kNumSegmentKinds) ? raw : 0;
}

double EdfScheduler::PredictedSegmentMsLocked(SegmentKind kind,
                                              int n_tokens) const noexcept {
  const int idx = SegmentIndex(kind);
  const double n = static_cast<double>(std::max(1, n_tokens));
  if (seg_init_[idx]) return seg_c_ms_per_tok_[idx] * n;
  // Smooth cold-start fallback if only full-layer warmup was observed so far.
  if (idx != 0 && seg_init_[0]) return 0.5 * seg_c_ms_per_tok_[0] * n;
  return 0.0;
}

double EdfScheduler::PredictedSegmentMs(SegmentKind kind,
                                        int n_tokens) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return PredictedSegmentMsLocked(kind, n_tokens);
}

double EdfScheduler::RecordSegmentSample(SegmentKind kind, double dt_ms,
                                         int n_tokens) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  const int idx = SegmentIndex(kind);
  const int safe_n = std::max(1, n_tokens);
  if (!std::isfinite(dt_ms) || dt_ms < 0.0) {
    return PredictedSegmentMsLocked(kind, safe_n);
  }
  const double n = static_cast<double>(safe_n);
  const double obs_c = dt_ms / n;
  if (!seg_init_[idx]) {
    seg_c_ms_per_tok_[idx] = obs_c;
    seg_sigma_ms_[idx] = 0.0;
    seg_init_[idx] = true;
  } else {
    const double pred = seg_c_ms_per_tok_[idx] * n;
    const double err = std::fabs(dt_ms - pred);
    seg_sigma_ms_[idx] =
        (1.0 - kRfc6298Beta) * seg_sigma_ms_[idx] + kRfc6298Beta * err;
    seg_c_ms_per_tok_[idx] =
        std::max(0.0, (1.0 - kRfc6298Alpha) * seg_c_ms_per_tok_[idx] +
                          kRfc6298Alpha * obs_c);
  }
  return seg_c_ms_per_tok_[idx] * n;
}

double EdfScheduler::PredictedArStepMsLocked(int batch_width) const noexcept {
  if (!ar_a_init_) return 0.0;
  const int extra = std::max(0, batch_width - 1);
  return ar_a_ms_ + ar_b_ms_ * static_cast<double>(extra);
}

double EdfScheduler::PredictedArStepMs(int batch_width) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return PredictedArStepMsLocked(batch_width);
}

double EdfScheduler::RecordArBatchSample(double batch_dt_ms,
                                         int batch_width) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (!std::isfinite(batch_dt_ms) || batch_dt_ms < 0.0) {
    return PredictedArStepMsLocked(batch_width);
  }
  if (batch_width <= 1) {
    if (!ar_a_init_) {
      ar_a_ms_ = batch_dt_ms;
      ar_sigma_ms_ = 0.0;
      ar_a_init_ = true;
    } else {
      const double err = std::fabs(batch_dt_ms - ar_a_ms_);
      ar_sigma_ms_ =
          (1.0 - kRfc6298Beta) * ar_sigma_ms_ + kRfc6298Beta * err;
      ar_a_ms_ = std::max(
          0.0, (1.0 - kRfc6298Alpha) * ar_a_ms_ + kRfc6298Alpha * batch_dt_ms);
    }
    return PredictedArStepMsLocked(1);
  }

  const double extra = static_cast<double>(batch_width - 1);
  if (!ar_a_init_) {
    ar_a_ms_ = batch_dt_ms;
    ar_sigma_ms_ = 0.0;
    ar_a_init_ = true;
    return PredictedArStepMsLocked(batch_width);
  }
  const double obs_b = std::max(0.0, (batch_dt_ms - ar_a_ms_) / extra);
  if (!ar_b_init_) {
    ar_b_ms_ = obs_b;
    ar_b_init_ = true;
  } else {
    const double pred = ar_a_ms_ + ar_b_ms_ * extra;
    const double err = std::fabs(batch_dt_ms - pred);
    ar_sigma_ms_ = (1.0 - kRfc6298Beta) * ar_sigma_ms_ + kRfc6298Beta * err;
    ar_b_ms_ = std::max(
        0.0, (1.0 - kRfc6298Alpha) * ar_b_ms_ + kRfc6298Alpha * obs_b);
  }
  return PredictedArStepMsLocked(batch_width);
}

double EdfScheduler::PredictedPrefillMsLocked(int n_in_tokens) const noexcept {
  if (!pre_init_) return 0.0;
  return pre_c_ms_per_tok_ * static_cast<double>(std::max(1, n_in_tokens));
}

double EdfScheduler::PredictedPrefillMs(int n_in_tokens) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return PredictedPrefillMsLocked(n_in_tokens);
}

double EdfScheduler::RecordPrefillSample(double dt_ms,
                                         int n_in_tokens) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  const int safe_n = std::max(1, n_in_tokens);
  if (!std::isfinite(dt_ms) || dt_ms < 0.0) {
    return PredictedPrefillMsLocked(safe_n);
  }
  const double n = static_cast<double>(safe_n);
  const double obs_c = dt_ms / n;
  if (!pre_init_) {
    pre_c_ms_per_tok_ = obs_c;
    pre_sigma_ms_ = 0.0;
    pre_init_ = true;
  } else {
    const double pred = pre_c_ms_per_tok_ * n;
    const double err = std::fabs(dt_ms - pred);
    pre_sigma_ms_ =
        (1.0 - kRfc6298Beta) * pre_sigma_ms_ + kRfc6298Beta * err;
    pre_c_ms_per_tok_ = std::max(
        0.0, (1.0 - kRfc6298Alpha) * pre_c_ms_per_tok_ + kRfc6298Alpha * obs_c);
  }
  return pre_c_ms_per_tok_ * n;
}

double EdfScheduler::GuardMsLocked(SegmentKind kind) const noexcept {
  const int idx = SegmentIndex(kind);
  const double sig_seg =
      seg_init_[idx] ? seg_sigma_ms_[idx] : (seg_init_[0] ? seg_sigma_ms_[0] : 0.0);
  return kRfc6298K * (sig_seg + ar_sigma_ms_);
}

double EdfScheduler::GuardMs(SegmentKind kind) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return GuardMsLocked(kind);
}

double EdfScheduler::PrefillGuardMsLocked() const noexcept {
  return kRfc6298K * (pre_sigma_ms_ + ar_sigma_ms_);
}

double EdfScheduler::PrefillGuardMs() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return PrefillGuardMsLocked();
}

int EdfScheduler::AnalyticalMaxBatchLocked(double override_tpot_slo_ms,
                                           int hbm_batch_cap) const noexcept {
  int cap = kMaxKernelBatchCap;
  if (hard_batch_cap_ > 0) cap = std::min(cap, hard_batch_cap_);
  if (hbm_batch_cap > 0) cap = std::min(cap, hbm_batch_cap);
  cap = std::max(1, cap);

  const double slo =
      (std::isfinite(override_tpot_slo_ms) && override_tpot_slo_ms > 0.0)
          ? override_tpot_slo_ms
          : tpot_slo_ms_;
  if (!ar_a_init_) return cap;
  const double rem = slo - ar_a_ms_ - GuardMsLocked(SegmentKind::kLayer);
  if (rem < 0.0) return 1;
  if (!ar_b_init_ || ar_b_ms_ <= 0.0) return cap;
  const double extra_f = std::floor(rem / ar_b_ms_);
  if (!std::isfinite(extra_f) || extra_f >= static_cast<double>(cap)) return cap;
  return std::max(1, std::min(cap, 1 + static_cast<int>(extra_f)));
}

int EdfScheduler::AnalyticalMaxBatch(double override_tpot_slo_ms,
                                     int hbm_batch_cap) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return AnalyticalMaxBatchLocked(override_tpot_slo_ms, hbm_batch_cap);
}

bool EdfScheduler::IsFeasible(double max_gap_ms, double override_tpot_slo_ms,
                              int batch_width, SegmentKind kind) const noexcept {
  if (!std::isfinite(max_gap_ms) || max_gap_ms < 0.0) return false;
  std::lock_guard<std::mutex> lock(mu_);
  const double slo =
      (std::isfinite(override_tpot_slo_ms) && override_tpot_slo_ms > 0.0)
          ? override_tpot_slo_ms
          : tpot_slo_ms_;
  const double budget = slo - PredictedArStepMsLocked(batch_width) - GuardMsLocked(kind);
  return max_gap_ms <= budget;
}

bool EdfScheduler::ShouldYield(double now_s, double earliest_deadline_s,
                               SegmentKind next_kind, int n_tokens,
                               int active_batch_width) const noexcept {
  if (!std::isfinite(now_s) || std::isnan(earliest_deadline_s)) return false;
  if (std::isinf(earliest_deadline_s)) return earliest_deadline_s < 0.0;
  std::lock_guard<std::mutex> lock(mu_);
  const double next_seg_ms = PredictedSegmentMsLocked(next_kind, n_tokens);
  const double predicted_finish_ms =
      (now_s - earliest_deadline_s) * 1000.0 + next_seg_ms +
      PredictedArStepMsLocked(active_batch_width) + GuardMsLocked(next_kind);
  return predicted_finish_ms >= 0.0;
}

bool EdfScheduler::ShouldYieldForPrefill(double now_s, double prefill_deadline_s,
                                         SegmentKind next_kind, int seg_n_tokens,
                                         int prefill_n_in_tokens) const noexcept {
  if (!std::isfinite(now_s) || std::isnan(prefill_deadline_s)) return false;
  if (std::isinf(prefill_deadline_s)) return prefill_deadline_s < 0.0;
  std::lock_guard<std::mutex> lock(mu_);
  const double next_seg_ms = PredictedSegmentMsLocked(next_kind, seg_n_tokens);
  const double pre_ms = PredictedPrefillMsLocked(prefill_n_in_tokens);
  const double ar1_ms = PredictedArStepMsLocked(1);
  const int idx = SegmentIndex(next_kind);
  const double sig_seg =
      seg_init_[idx] ? seg_sigma_ms_[idx] : (seg_init_[0] ? seg_sigma_ms_[0] : 0.0);
  const double guard_ms = kRfc6298K * (sig_seg + pre_sigma_ms_ + ar_sigma_ms_);
  const double predicted_finish_ms =
      (now_s - prefill_deadline_s) * 1000.0 + next_seg_ms + pre_ms + ar1_ms +
      guard_ms;
  return predicted_finish_ms >= 0.0;
}

void EdfScheduler::SelectMicrobatch(
    double now_s, const double* deadlines_s, const double* tpot_slos_ms,
    size_t num_tasks, int hbm_batch_cap, std::vector<size_t>* out_due_indices,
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
  const size_t leader_idx = ordered[0];
  const double leader_dl_s = norm_dl(deadlines_s[leader_idx]);
  const double leader_slo_ms =
      (tpot_slos_ms != nullptr && std::isfinite(tpot_slos_ms[leader_idx]) &&
       tpot_slos_ms[leader_idx] > 0.0)
          ? tpot_slos_ms[leader_idx]
          : tpot_slo_ms_;
  const size_t max_serve =
      static_cast<size_t>(AnalyticalMaxBatchLocked(leader_slo_ms, hbm_batch_cap));
  const double earliest_slack_ms = (leader_dl_s - safe_now) * 1000.0;
  const bool earliest_feasible_solo =
      (earliest_slack_ms >= PredictedArStepMsLocked(1));

  size_t due_count = 0;
  for (size_t rank = 0; rank < ordered.size(); ++rank) {
    const size_t idx = ordered[rank];
    if (rank == 0) {
      if (out_due_indices) out_due_indices->push_back(idx);
      ++due_count;
      continue;
    }
    if (due_count >= max_serve) {
      if (out_deferred_indices) out_deferred_indices->push_back(idx);
      continue;
    }
    const double dl_j = norm_dl(deadlines_s[idx]);
    // Rule 2: coalesce iff d_j < d'_lead = now + hat_t_ar(|S|) + D_ar^lead
    // (also admitting identical-deadline peers when hat_t_ar == 0 on cold start).
    const double d_prime_lead_s =
        safe_now +
        (PredictedArStepMsLocked(static_cast<int>(due_count)) + leader_slo_ms) /
            1000.0;
    const int cand_width = static_cast<int>(due_count) + 1;
    const double pred_cand_ms = PredictedArStepMsLocked(cand_width);
    const bool breaks_leader =
        earliest_feasible_solo && (pred_cand_ms > earliest_slack_ms);
    const bool precedes_next_leader =
        (dl_j < d_prime_lead_s) || (dl_j <= leader_dl_s);
    if (precedes_next_leader && !breaks_leader) {
      if (out_due_indices) out_due_indices->push_back(idx);
      ++due_count;
    } else {
      if (out_deferred_indices) out_deferred_indices->push_back(idx);
    }
  }
}

bool EdfScheduler::ShouldAdmitPrefill(double now_s, double prefill_deadline_s,
                                      int n_in_tokens,
                                      double earliest_decode_deadline_s,
                                      int live_decode_count) const noexcept {
  if (live_decode_count <= 0) return true;
  if (!std::isfinite(now_s) || std::isnan(prefill_deadline_s)) return false;
  if (std::isnan(earliest_decode_deadline_s) ||
      std::isinf(earliest_decode_deadline_s)) {
    return earliest_decode_deadline_s > 0.0 || std::isnan(earliest_decode_deadline_s);
  }
  // Condition (b): prefill's own deadline is earliest overall.
  if (prefill_deadline_s <= earliest_decode_deadline_s) return true;
  // Condition (a): hat_t_pre + t_grd_pre <= min remaining decode laxity.
  std::lock_guard<std::mutex> lock(mu_);
  const double min_decode_slack_ms =
      (earliest_decode_deadline_s - now_s) * 1000.0;
  const double decode_laxity_ms =
      min_decode_slack_ms - PredictedArStepMsLocked(live_decode_count);
  const double prefill_need_ms =
      PredictedPrefillMsLocked(n_in_tokens) + PrefillGuardMsLocked();
  return prefill_need_ms <= decode_laxity_ms;
}

EdfDiagnostics EdfScheduler::Diagnostics() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  EdfDiagnostics d;
  for (int i = 0; i < kNumSegmentKinds; ++i) {
    d.seg_c_ms_per_tok[i] = seg_c_ms_per_tok_[i];
    d.seg_sigma_ms[i] = seg_sigma_ms_[i];
    d.seg_init[i] = seg_init_[i] ? 1 : 0;
  }
  d.ar_a_ms = ar_a_ms_;
  d.ar_b_ms = ar_b_ms_;
  d.ar_sigma_ms = ar_sigma_ms_;
  d.ar_a_init = ar_a_init_ ? 1 : 0;
  d.ar_b_init = ar_b_init_ ? 1 : 0;
  d.pre_c_ms_per_tok = pre_c_ms_per_tok_;
  d.pre_sigma_ms = pre_sigma_ms_;
  d.pre_init = pre_init_ ? 1 : 0;
  d.guard_layer_ms = GuardMsLocked(SegmentKind::kLayer);
  d.guard_attn_ms = GuardMsLocked(SegmentKind::kAttn);
  d.guard_mlp_ms = GuardMsLocked(SegmentKind::kMlp);
  d.guard_prefill_ms = PrefillGuardMsLocked();
  return d;
}

}  // namespace crossfade::control
