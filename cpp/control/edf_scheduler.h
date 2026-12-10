// Copyright 2026 Crossfade Authors.
// Batch-width-aware k-layer EDF preemption & microbatch coalescing scheduler
// implementing Eq. (1), Eq. (2), and Algorithm 1.

#ifndef CROSSFADE_CONTROL_EDF_SCHEDULER_H_
#define CROSSFADE_CONTROL_EDF_SCHEDULER_H_

#include <cstddef>
#include <mutex>
#include <vector>

namespace crossfade::control {

enum class PreemptionQuantum : int {
  kLayer = 0,
  kCfgBranch = 1,
  kSubLayer = 2,
};

struct EdfConfig {
  int num_layers = 28;
  double tpot_slo_ms = 101.4;
  double guard_ms = 12.0;
  double init_layer_ms = 10.5;
  double init_ar_step_ms = 51.0;
  int max_microbatch_cap = 8;
};

class EdfScheduler {
 public:
  explicit EdfScheduler(EdfConfig cfg = EdfConfig{}) noexcept;

  void SetState(double tpot_slo_ms, double guard_ms, double ema_layer_ms,
                double ema_ar_step_ms, int max_microbatch_cap) noexcept;
  void GetEmas(double* out_ema_layer_ms, double* out_ema_ar_step_ms) const noexcept;

  double PredictedArStepMs(int batch_width) const noexcept;
  double CoalesceWindowMs(int cand_batch_width) const noexcept;
  int AdaptiveChunkLayers(double override_tpot_slo_ms,
                          int active_batch_width) const noexcept;
  // Analytical hierarchical quantum selection (Eq. 1): stays at kLayer when
  // layer_ms + t_ar(B) + t_grd <= D_ar, refining to kCfgBranch or kSubLayer
  // under tight CUDA-Graph / high-resolution budgets.
  PreemptionQuantum SelectQuantumTier(double override_tpot_slo_ms,
                                      int active_batch_width, double layer_ms,
                                      double cfg_branch_ms,
                                      double sublayer_ms) const noexcept;

  double RecordLayerSample(double layer_dt_ms) noexcept;
  double RecordArBatchSample(double batch_dt_ms, int batch_width) noexcept;

  bool ShouldYield(double now_s, double earliest_deadline_s,
                   double next_unit_ms, int active_batch_width) const noexcept;

  void SelectMicrobatch(double now_s, const double* deadlines_s,
                        size_t num_tasks, bool force_all_urgent,
                        std::vector<size_t>* out_due_indices,
                        std::vector<size_t>* out_deferred_indices) const;

 private:
  double PredictedArStepMsLocked(int batch_width) const noexcept;
  double CoalesceWindowMsLocked(int cand_batch_width) const noexcept;
  int AdaptiveChunkLayersLocked(double override_tpot_slo_ms,
                                int active_batch_width) const noexcept;

  mutable std::mutex mu_;
  int num_layers_ = 28;          // Guarded by mu_.
  double tpot_slo_ms_ = 101.4;   // Guarded by mu_.
  double guard_ms_ = 12.0;       // Guarded by mu_.
  double ema_layer_ms_ = 10.5;   // Guarded by mu_.
  double ema_ar_base_ms_ = 51.0; // Guarded by mu_.
  double ema_ar_per_extra_ms_ = 3.5;  // Guarded by mu_.
  int max_microbatch_cap_ = 8;   // Guarded by mu_.
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_EDF_SCHEDULER_H_
