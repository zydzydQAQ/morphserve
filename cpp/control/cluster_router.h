// Copyright 2026 Crossfade Authors.
// Physics-driven contention-aware dual-path router (Eqs. 3–4), resource
// reservation ledger, analytical H2D timeline, and late-binding work-steal.

#ifndef CROSSFADE_CONTROL_CLUSTER_ROUTER_H_
#define CROSSFADE_CONTROL_CLUSTER_ROUTER_H_

#include "topology_atlas.h"

#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crossfade::control {

enum class RoutingMode : int {
  kDualPath = 0,
  kLocalOnly = 1,
  kStaticFission = 2,
  kTwoStageShm = 3,
};

enum class WorkerRole : int {
  kHybrid = 0,
  kUnd = 1,
  kGen = 2,
};

enum class RoutePath : int {
  kInPlaceMorph = 0,
  kStateShip = 1,
};

enum class ShipMode : int {
  kNone = 0,
  kNcclDual = 1,
  kNcclStatic = 2,
  kShmStatic = 3,
};

enum class ModalityPlan : int {
  kArOnly = 0,
  kCotThenDit = 1,
  kDitT2i = 2,
  kDitEdit = 3,
};

struct RouterConfig {
  RoutingMode routing_mode = RoutingMode::kDualPath;
  bool use_h2d_pacer = true;
  int max_concurrent_h2d_per_half = 1;
  bool allow_cross_half_ship = true;
  bool allow_inter_node_ship = true;
  std::optional<double> state_handoff_ms_override;
};

struct WorkerState {
  int gpu_id = 0;
  WorkerRole role = WorkerRole::kHybrid;
  double expert_alpha = 1.0;
  double queue_wait_ms = 0.0;
  int64_t kv_free_bytes = 12LL * kGiB;
  bool post_evict = false;
  int colocated_ar_b = 0;
  int active_dit_resolution = 0;
  double active_dit_remaining_ms = 0.0;
};

struct InitialPlaceRequest {
  ModalityPlan modality = ModalityPlan::kArOnly;
  CptgArch arch = CptgArch::kTightMot;
  bool preemptive = true;
  int max_preemptions_per_gpu = 16;
  int64_t min_kv_bytes = 0;
  std::vector<int> gpu_busy;
  std::vector<int> active_dit_ranks;
  std::vector<int> active_preemptions;
  std::vector<int> active_dit_height;
  std::vector<double> feasible_queue_wait_ms;
};

struct TransitionRequest {
  int src_gpu = 0;
  CptgArch arch = CptgArch::kTightMot;
  ModelFamily model_family = ModelFamily::kBagel;
  int64_t kv_bytes = 0;
  int64_t bridge_bytes = 0;
  int64_t gen_expert_bytes = 0;
  double dit_step1_ms = 0.0;
  int dit_total_steps = 1;
  int num_layers = 1;
  int resolution = 0;
  double est_dit_ms = 0.0;
  double now_ms = 0.0;
  double src_hold_credit_ms = 0.0;
  bool src_lock_held = false;
  std::vector<int> gpu_busy;
  std::vector<double> feasible_queue_wait_ms;

  int64_t EffectiveStateBytes() const noexcept {
    return (arch == CptgArch::kBridgeMllmDit && bridge_bytes > 0) ? bridge_bytes
                                                                  : kv_bytes;
  }
};

struct RouteDecision {
  RoutePath path = RoutePath::kInPlaceMorph;
  ShipMode ship_mode = ShipMode::kNone;
  int src_gpu = 0;
  int dst_gpu = 0;
  double t_ship_ms = -1.0;
  double t_morph_ms = 0.0;
  double chosen_cost_ms = 0.0;
  double selected_bw_gbps = 0.0;
  FabricTier hop_tier = FabricTier::kSelf;
  int64_t reserved_kv_bytes = 0;
};

struct WorkStealCandidate {
  uint64_t waiter_id = 0;
  int src_gpu = 0;
  int origin_gpu = 0;
  double wait_ahead_ms = 0.0;
  int64_t est_mem_bytes = 0;
  int64_t state_bytes = 0;
  int64_t gen_expert_bytes = 0;
  double dit_step1_ms = 0.0;
  int num_layers = 1;
  int resolution = 0;
  CptgArch arch = CptgArch::kTightMot;
  ModelFamily model_family = ModelFamily::kBagel;
};

class ClusterRouter {
 public:
  ClusterRouter(ClusterTopology topology, PerformanceAtlas atlas,
                RouterConfig config);

  const ClusterTopology& Topology() const noexcept { return topology_; }

  void InitWorkers(const std::vector<WorkerRole>& roles,
                   const std::vector<double>& initial_alphas,
                   const std::vector<int64_t>& kv_free_bytes);

  bool GetWorkerState(int gpu_id, WorkerState* out) const noexcept;
  void UpdateTelemetry(int gpu_id, std::optional<double> expert_alpha,
                       std::optional<int64_t> kv_free_bytes,
                       std::optional<int64_t> telemetry_seq);
  void SetColocatedArCount(int gpu_id, int count);
  void SetActiveDit(int gpu_id, int resolution, double remaining_ms);

  // Live physical-domain in-flight transfer counters for real-time contention pricing.
  void BeginP2pTransfer(int src_gpu, int dst_gpu);
  void EndP2pTransfer(int src_gpu, int dst_gpu);
  void BeginH2dTransfer(int gpu_id);
  void EndH2dTransfer(int gpu_id);
  int ActiveP2pCount(int src_gpu, int dst_gpu) const noexcept;
  int ActiveH2dCount(int gpu_id) const noexcept;

  // Online RFC 6298 (alpha = 1/8) estimator for full cuMemMap + cuMemSetAccess latency.
  void RecordMapSample(double map_ms, double missing_frac);
  double EstimatedFullMapMs() const noexcept;

  // Online AR roofline parameters for zero-knob physical TDM colocation stretch.
  void SetArTdmParams(double ar_a_ms, double ar_b_ms,
                      double tpot_slo_ms) noexcept;

  int SelectInitialGpu(const InitialPlaceRequest& req);
  int SelectOomRetryGpu(int failed_gpu, const std::vector<int>& gpu_busy,
                        int64_t min_kv_bytes = 0) const;

  // Plans Path A vs Path B via Eqs. (3)–(4) and atomically reserves queue/KV/H2D.
  bool PlanTransition(const TransitionRequest& req, RouteDecision* out);

  // Late-binding re-evaluation of Eq. (4) when a peer GPU becomes idle.
  // Returns index maximizing positive latency gain (wait_ahead - t_ship - t_morph),
  // or -1 if no candidate yields net positive latency reduction.
  int SelectWorkSteal(int idle_gpu, double now_ms,
                      const std::vector<WorkStealCandidate>& candidates) const;

  void ReserveQueue(int gpu_id, double delta_ms);
  void ReleaseQueue(int gpu_id, double delta_ms);
  void ReserveKv(int gpu_id, int64_t bytes);
  void ReleaseKv(int gpu_id, int64_t bytes,
                 std::optional<int64_t> latest_kv_free_bytes = std::nullopt,
                 std::optional<int64_t> telemetry_seq = std::nullopt);
  void ReassignDitReservation(int old_gpu, int new_gpu, double est_dit_ms,
                              int64_t kv_bytes_to_move,
                              bool release_kv_on_new);

  double AnalyticalCrossoverKvMib(double alpha, int64_t gen_expert_bytes,
                                  double dit_step1_ms, int src_gpu, int dst_gpu,
                                  int num_layers = 1) const;

 private:
  // Analytical per-PCIe-half H2D slot timeline (zero OS/filesystem deps).
  class H2dTimeline {
   public:
    void Reset(const std::unordered_map<int, int>& gpu_to_group,
               int max_concurrent);
    double PredictedWaitMs(int gpu_id, double now_ms) const noexcept;
    double ReserveSlot(int gpu_id, double duration_ms, double now_ms) noexcept;

   private:
    std::unordered_map<int, int> gpu_to_group_;
    std::unordered_map<int, std::vector<double>> busy_until_ms_;
  };

  int ActiveP2pLocked(int src_gpu, int dst_gpu) const noexcept;
  int ActiveH2dLocked(int gpu_id) const noexcept;
  double EffectiveP2pWithContentionLocked(int src_gpu,
                                          int dst_gpu) const noexcept;
  int ProspectiveH2dConcurrencyLocked(int gpu_id) const noexcept;

  double StretchedQueueWaitMsLocked(const TransitionRequest& req,
                                    const WorkerState& w) const noexcept;
  std::pair<double, double> EvalPathBLocked(const TransitionRequest& req,
                                            const WorkerState& src_w,
                                            double now_ms) const noexcept;
  std::pair<double, double> EvalPathALocked(const TransitionRequest& req,
                                            const WorkerState& src_w,
                                            const WorkerState& dst_w,
                                            double now_ms) const noexcept;
  int SelectStaticGenLocked(const TransitionRequest& req,
                            const std::vector<WorkerState>& eval_w,
                            const std::vector<int>& gpu_busy) const noexcept;
  RouteDecision DecideDualPathLocked(
      const TransitionRequest& req,
      const std::vector<WorkerState>& eval_w) const noexcept;

  ClusterTopology topology_;
  PerformanceAtlas atlas_;
  RouterConfig config_;

  mutable std::mutex mu_;
  std::vector<WorkerState> workers_;           // Guarded by mu_.
  std::vector<int64_t> raw_kv_free_bytes_;     // Guarded by mu_.
  std::vector<int64_t> inflight_kv_reserved_;  // Guarded by mu_.
  std::vector<int64_t> last_telemetry_seq_;    // Guarded by mu_.
  std::vector<int> static_und_ranks_;          // Guarded by mu_.
  std::vector<int> static_gen_ranks_;          // Guarded by mu_.
  H2dTimeline h2d_timeline_;                   // Guarded by mu_.
  int rr_cursor_ = 0;                          // Guarded by mu_.

  // Live fabric-domain contention counters (guarded by mu_).
  std::unordered_map<int, int> active_intra_half_p2p_;
  std::unordered_map<int, int> active_inter_socket_p2p_;
  int active_inter_node_p2p_ = 0;
  std::unordered_map<int, int> active_h2d_per_half_;

  // Online RFC 6298 full cuMemMap estimate & AR TDM parameters (guarded by mu_).
  double map_overhead_ms_full_ = 0.0;
  bool map_overhead_init_ = false;
  double ar_a_ms_ = 0.0;
  double ar_b_ms_ = 0.0;
  double ar_tpot_slo_ms_ = 0.0;
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_CLUSTER_ROUTER_H_
