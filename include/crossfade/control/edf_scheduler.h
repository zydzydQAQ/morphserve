// Copyright 2026 Crossfade Authors.
// Zero-tuned-parameter sub-step EDF preemption & deadline-precedence coalescing
// scheduler with RFC 6298 (Jacobson/Karels) online latency/variance estimators.

#ifndef CROSSFADE_CONTROL_EDF_SCHEDULER_H_
#define CROSSFADE_CONTROL_EDF_SCHEDULER_H_

#include <cstddef>
#include <mutex>
#include <vector>

namespace crossfade::control {

inline constexpr double kRfc6298Alpha = 0.125;  // 1/8
inline constexpr double kRfc6298Beta = 0.25;    // 1/4
inline constexpr double kRfc6298K = 4.0;
inline constexpr int kMaxKernelBatchCap = 16;

enum class SegmentKind : int {
  kLayer = 0,  // Full DiT layer / block
  kAttn = 1,   // Attention half (layer entry -> post_attention_layernorm)
  kMlp = 2,    // MLP half (post_attention_layernorm -> layer exit)
};
inline constexpr int kNumSegmentKinds = 3;

struct EdfConfig {
  double tpot_slo_ms = 101.4;
  int hard_batch_cap = 0;
};

struct EdfDiagnostics {
  double seg_c_ms_per_tok[kNumSegmentKinds] = {0.0, 0.0, 0.0};
  double seg_sigma_ms[kNumSegmentKinds] = {0.0, 0.0, 0.0};
  int seg_init[kNumSegmentKinds] = {0, 0, 0};
  double ar_a_ms = 0.0;
  double ar_b_ms = 0.0;
  double ar_sigma_ms = 0.0;
  int ar_a_init = 0;
  int ar_b_init = 0;
  double pre_c_ms_per_tok = 0.0;
  double pre_sigma_ms = 0.0;
  int pre_init = 0;
  double guard_layer_ms = 0.0;
  double guard_attn_ms = 0.0;
  double guard_mlp_ms = 0.0;
  double guard_prefill_ms = 0.0;
};

class EdfScheduler {
 public:
  explicit EdfScheduler(EdfConfig cfg = EdfConfig{}) noexcept;

  double RecordSegmentSample(SegmentKind kind, double dt_ms,
                             int n_tokens) noexcept;
  double PredictedSegmentMs(SegmentKind kind, int n_tokens) const noexcept;

  double RecordArBatchSample(double batch_dt_ms, int batch_width) noexcept;
  double PredictedArStepMs(int batch_width) const noexcept;

  double RecordPrefillSample(double dt_ms, int n_in_tokens) noexcept;

  double GuardMs(SegmentKind kind = SegmentKind::kLayer) const noexcept;

  int AnalyticalMaxBatch(double override_tpot_slo_ms,
                         int hbm_batch_cap) const noexcept;

  bool IsFeasible(double max_gap_ms, double override_tpot_slo_ms,
                  int batch_width,
                  SegmentKind kind = SegmentKind::kLayer) const noexcept;

  bool ShouldYield(double now_s, double earliest_deadline_s,
                   SegmentKind next_kind, int n_tokens,
                   int active_batch_width) const noexcept;

  bool ShouldYieldForPrefill(double now_s, double prefill_deadline_s,
                             SegmentKind next_kind, int seg_n_tokens,
                             int prefill_n_in_tokens) const noexcept;

  void SelectMicrobatch(double now_s, const double* deadlines_s,
                        const double* tpot_slos_ms, size_t num_tasks,
                        int hbm_batch_cap,
                        std::vector<size_t>* out_due_indices,
                        std::vector<size_t>* out_deferred_indices) const;

  bool ShouldAdmitPrefill(double now_s, double prefill_deadline_s,
                          int n_in_tokens, double earliest_decode_deadline_s,
                          int live_decode_count) const noexcept;

  EdfDiagnostics Diagnostics() const noexcept;

 private:
  static int SegmentIndex(SegmentKind kind) noexcept;
  double PredictedSegmentMsLocked(SegmentKind kind, int n_tokens) const noexcept;
  double PredictedArStepMsLocked(int batch_width) const noexcept;
  double PredictedPrefillMsLocked(int n_in_tokens) const noexcept;
  double GuardMsLocked(SegmentKind kind) const noexcept;
  double PrefillGuardMsLocked() const noexcept;
  int AnalyticalMaxBatchLocked(double override_tpot_slo_ms,
                               int hbm_batch_cap) const noexcept;

  mutable std::mutex mu_;
  double tpot_slo_ms_ = 101.4;
  int hard_batch_cap_ = 0;

  bool seg_init_[kNumSegmentKinds] = {false, false, false};
  double seg_c_ms_per_tok_[kNumSegmentKinds] = {0.0, 0.0, 0.0};
  double seg_sigma_ms_[kNumSegmentKinds] = {0.0, 0.0, 0.0};

  bool ar_a_init_ = false;
  bool ar_b_init_ = false;
  double ar_a_ms_ = 0.0;
  double ar_b_ms_ = 0.0;
  double ar_sigma_ms_ = 0.0;

  bool pre_init_ = false;
  double pre_c_ms_per_tok_ = 0.0;
  double pre_sigma_ms_ = 0.0;
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_EDF_SCHEDULER_H_
