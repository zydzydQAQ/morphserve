// Copyright 2026 Crossfade Authors.
// Topology and closed-form analytical flow-shop performance model for the
// C++17 Control Plane (zero hardcoded lookup tables, zero CUDA/OS deps).

#ifndef CROSSFADE_CONTROL_TOPOLOGY_ATLAS_H_
#define CROSSFADE_CONTROL_TOPOLOGY_ATLAS_H_

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace crossfade::control {

inline constexpr int64_t kMiB = 1LL << 20;
inline constexpr int64_t kGiB = 1LL << 30;

enum class FabricTier : int {
  kSelf = 0,
  kIntraHalf = 1,
  kInterSocket = 2,
  kInterNode = 3,
};

enum class ModelFamily : int {
  kBagel = 0,
  kInternVlU = 1,
  kSynthetic = 2,
};

enum class CptgArch : int {
  kTightMot = 0,
  kBridgeMllmDit = 1,
};

struct PcieHalfGroup {
  int group_id = 0;
  int numa_node = 0;
  std::vector<int> gpu_ids;
  double aggregate_h2d_gbps = 10.35;
  double solo_h2d_gbps = 8.75;
};

struct ClusterTopology {
  int num_gpus = 8;
  int gpus_per_node = 8;
  std::vector<PcieHalfGroup> half_groups;
  double intra_half_p2p_cap_gbps = 19.67;
  double cross_half_p2p_cap_gbps = 9.98;
  double inter_node_p2p_cap_gbps = 11.50;
  double intra_node_handoff_ms = 3.0;
  double inter_node_handoff_ms = 8.0;
  std::vector<std::vector<double>> p2p_bw_gbps;

  static ClusterTopology A100Pcie8GpuDefault();
  static ClusterTopology FromMeasurements(
      int world_size, int gpus_per_node, double intra_bw_gbps,
      double socket_bw_gbps, double inter_bw_gbps, double solo_h2d_gbps,
      double agg_h2d_gbps, double intra_handoff_ms = 3.0,
      double inter_handoff_ms = 8.0, double intra_cap_gbps = 0.0,
      double socket_cap_gbps = 0.0, double inter_cap_gbps = 0.0);

  int NodeOf(int gpu_id) const noexcept;
  bool SameNode(int gpu_a, int gpu_b) const noexcept;
  int HalfGroupIdOf(int gpu_id) const noexcept;
  int NumaNodeOf(int gpu_id) const noexcept;
  bool SameHalf(int gpu_a, int gpu_b) const noexcept;
  FabricTier Tier(int src_gpu, int dst_gpu) const noexcept;
  double HandoffMs(int src_gpu, int dst_gpu) const noexcept;
  double SoloH2dGbps(int gpu_id) const noexcept;
  double EffectiveH2dGbps(int gpu_id, int active_h2d_same_half) const noexcept;
  double EffectiveP2pGbps(int src_gpu, int dst_gpu,
                          int concurrent_intra_half = 1,
                          int concurrent_cross_half = 1,
                          int concurrent_inter_node = 1) const noexcept;
  std::vector<int> PeerCandidates(int src_gpu,
                                  bool prefer_same_half = true) const;
  std::unordered_map<int, int> GpuToGroupMap() const;

 private:
  const PcieHalfGroup* FindHalfGroup(int gpu_id) const noexcept;
};

struct MorphStallEstimate {
  double raw_h2d_ms = 0.0;
  double exposed_stall_ms = 0.0;
  double map_ms = 0.0;
  double hidden_frac = 1.0;
};

// Pure analytical performance model (Eq. 3 exact two-stage flow-shop recurrence
// with eta === 1.0 + zero-knob physical TDM AR/DiT colocation stretch).
class PerformanceAtlas {
 public:
  static PerformanceAtlas Default() noexcept { return PerformanceAtlas{}; }

  // Eq. (3): Exact two-stage flow-shop recurrence for layer-pipelined morphing.
  static MorphStallEstimate EstimatePipelineAnalytical(
      double alpha_g, bool is_post_evict, int64_t gen_expert_bytes,
      double bw_h2d_gbps, double dit_step1_ms, double map_overhead_ms_full,
      int num_layers) noexcept;

  // Zero-knob physical TDM colocation stretch:
  //   stretch(B) = 1 + t_ar(B) / max(t_lay, D_ar - t_ar(B)).
  // Reduces to exact TDM D_ar / (D_ar - t_ar) in the feasible regime and caps
  // naturally at 1 + t_ar / t_lay under saturation; returns 1.0 when unobserved.
  static double DitStepStretchFactor(int colocated_ar_b, double ar_step_ms,
                                     double tpot_slo_ms,
                                     double dit_layer_ms) noexcept;
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_TOPOLOGY_ATLAS_H_
