// Copyright 2026 Crossfade Authors.
// Zero-tuned-parameter sub-step EDF preemption & deadline-precedence coalescing
// scheduler with RFC 6298 (Jacobson/Karels) online latency/variance estimators.

#ifndef CROSSFADE_CONTROL_EDF_SCHEDULER_H_
#define CROSSFADE_CONTROL_EDF_SCHEDULER_H_

#include <cstddef>
#include <mutex>
#include <vector>

namespace crossfade::control {

// Standard TCP RTT/variance estimator constants (Jacobson/Karels, RFC 6298).
inline constexpr double kRfc6298Alpha = 0.125;  // 1/8
inline constexpr double kRfc6298Beta = 0.25;    // 1/4
inline constexpr double kRfc6298K = 4.0;
// BI-Triton batch-invariant decode kernel hardware ceiling (MAX_BATCH_INVARIANT_M).
inline constexpr int kMaxKernelBatchCap = 16;

// Arithmetic-invariant DiT preemption segment types.
enum class SegmentKind : int {
  kLayer = 0,  // Full DiT layer / block
  kAttn = 1,   // Attention half (layer entry -> post_attention_layernorm)
  kMlp = 2,    // MLP half (post_attention_layernorm -> layer exit)
};
inline constexpr int kNumSegmentKinds = 3;

struct EdfConfig {
  int num_layers = 28;
  double tpot_slo_ms = 101.4;
  // <= 0 uses analytical B_max capped by kMaxKernelBatchCap; > 0 applies an
  // explicit hard ceiling (e.g., 1 for the -Coalesce ablation).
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

  // Token-normalized segment estimator: hat_t_seg = hat_c_seg * n_q.
  double RecordSegmentSample(SegmentKind kind, double dt_ms,
                             int n_tokens) noexcept;
  double PredictedSegmentMs(SegmentKind kind, int n_tokens) const noexcept;

  // Memory-bandwidth roofline AR batch estimator: hat_t_ar(B) = a + b*(B - 1).
  double RecordArBatchSample(double batch_dt_ms, int batch_width) noexcept;
  double PredictedArStepMs(int batch_width) const noexcept;

  // Token-normalized prefill estimator: hat_t_pre = hat_c_pre * n_in.
  double RecordPrefillSample(double dt_ms, int n_in_tokens) noexcept;
  double PredictedPrefillMs(int n_in_tokens) const noexcept;

  // Jacobson/Karels adaptive guard: K * (sigma_seg + sigma_ar).
  double GuardMs(SegmentKind kind = SegmentKind::kLayer) const noexcept;
  double PrefillGuardMs() const noexcept;

  // Analytical B_max = min(max{B: hat_t_ar(B) + t_grd <= D_ar}, hbm_cap, 16, hard_cap).
  int AnalyticalMaxBatch(double override_tpot_slo_ms,
                         int hbm_batch_cap) const noexcept;

  // Feasibility theorem: TPOT SLO is feasible iff max_gap <= D_ar - hat_t_ar(B) - t_grd.
  bool IsFeasible(double max_gap_ms, double override_tpot_slo_ms,
                  int batch_width,
                  SegmentKind kind = SegmentKind::kLayer) const noexcept;

  // Rule 1 (latest safe boundary): yield iff
  //   now + hat_t_seg(next_kind, n_tokens) + hat_t_ar(B_act) + t_grd >= earliest_deadline.
  bool ShouldYield(double now_s, double earliest_deadline_s,
                   SegmentKind next_kind, int n_tokens,
                   int active_batch_width) const noexcept;

  // Rule 1 applied to a pending prefill deadline (TTFT SLO).
  bool ShouldYieldForPrefill(double now_s, double prefill_deadline_s,
                             SegmentKind next_kind, int seg_n_tokens,
                             int prefill_n_in_tokens) const noexcept;

  // Rule 2 (deadline-precedence coalescing with leader-safety invariant):
  // Admit leader (earliest deadline), then coalesce follower j iff
  //   d_j < now + hat_t_ar(|S|) + D_ar^lead
  // without breaking a solo-feasible leader or exceeding analytical B_max.
  void SelectMicrobatch(double now_s, const double* deadlines_s,
                        const double* tpot_slos_ms, size_t num_tasks,
                        int hbm_batch_cap,
                        std::vector<size_t>* out_due_indices,
                        std::vector<size_t>* out_deferred_indices) const;

  // EDF prefill admission: admit iff either
  //   (a) hat_t_pre + t_grd_pre <= min live decode laxity after decode batch, or
  //   (b) prefill_deadline_s <= earliest_decode_deadline_s (earliest overall).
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
  int num_layers_ = 28;        // Guarded by mu_.
  double tpot_slo_ms_ = 101.4; // Guarded by mu_.
  int hard_batch_cap_ = 0;     // Guarded by mu_.

  // Segment estimators (first-sample initialized, zero hardcoded priors).
  bool seg_init_[kNumSegmentKinds] = {false, false, false};
  double seg_c_ms_per_tok_[kNumSegmentKinds] = {0.0, 0.0, 0.0};
  double seg_sigma_ms_[kNumSegmentKinds] = {0.0, 0.0, 0.0};

  // AR decode batch linear estimator: hat_t_ar(B) = a + b*(B - 1).
  bool ar_a_init_ = false;
  bool ar_b_init_ = false;
  double ar_a_ms_ = 0.0;
  double ar_b_ms_ = 0.0;
  double ar_sigma_ms_ = 0.0;

  // Prefill linear estimator: hat_t_pre(n_in) = c_pre * n_in.
  bool pre_init_ = false;
  double pre_c_ms_per_tok_ = 0.0;
  double pre_sigma_ms_ = 0.0;
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_EDF_SCHEDULER_H_
