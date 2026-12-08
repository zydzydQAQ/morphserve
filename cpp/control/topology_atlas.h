// Copyright 2026 Crossfade Authors.
// Topology, latency profile, and 3D roofline performance atlas for the C++17
// Control Plane (zero JSON, zero CUDA/OS dependencies).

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
      double inter_handoff_ms = 8.0);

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

struct MorphAnchor {
  ModelFamily model_family = ModelFamily::kBagel;
  int resolution = 512;
  double alpha_g = 0.0;
  bool is_post_evict = false;
  double raw_h2d_ms = 0.0;
  double exposed_stall_ms = 0.0;
  double map_ms = 0.0;
};

struct ColocStretchAnchor {
  ModelFamily model_family = ModelFamily::kBagel;
  int resolution = 512;
  int colocated_ar_b = 0;
  double step_stretch_factor = 1.0;
};

struct MorphStallEstimate {
  double raw_h2d_ms = 0.0;
  double exposed_stall_ms = 0.0;
  double map_ms = 0.0;
  double hidden_frac = 1.0;
  bool from_atlas = false;
};

class PerformanceAtlas {
 public:
  static PerformanceAtlas A100Default();

  void SetRefSoloH2dGbps(double gbps) noexcept {
    if (gbps > 0.0) ref_solo_h2d_gbps_ = gbps;
  }
  void SetRefNumLayers(int num_layers) noexcept {
    if (num_layers > 0) ref_num_layers_ = num_layers;
  }
  void SetRefExpertBytes(ModelFamily family, int64_t bytes);
  void ReplaceAnchors(std::vector<MorphAnchor> morph_anchors,
                      std::vector<ColocStretchAnchor> coloc_anchors);
  void ReplaceMorphAnchors(std::vector<MorphAnchor> morph_anchors);
  void ReplaceColocAnchors(std::vector<ColocStretchAnchor> coloc_anchors);

  int RefNumLayers() const noexcept { return ref_num_layers_; }
  double RefSoloH2dGbps() const noexcept { return ref_solo_h2d_gbps_; }
  int64_t RefExpertBytesFor(ModelFamily family) const noexcept;

  // Eq. (3): Exact two-stage flow-shop recurrence for layer-pipelined morphing.
  static MorphStallEstimate EstimatePipelineAnalytical(
      double alpha_g, bool is_post_evict, int64_t gen_expert_bytes,
      double bw_h2d_gbps, double dit_step1_ms, double map_overhead_ms_full,
      double overlap_efficiency, int num_layers) noexcept;

  MorphStallEstimate EstimateMorphStall(
      ModelFamily family, int resolution, double alpha_g, bool is_post_evict,
      int64_t gen_expert_bytes, double bw_h2d_gbps, double dit_step1_ms,
      double map_overhead_ms_full, double overlap_efficiency,
      int num_layers) const noexcept;

  double DitStepStretchFactor(ModelFamily family, int resolution,
                              int colocated_ar_b) const noexcept;

 private:
  struct MorphResSlice {
    int resolution = 512;
    std::vector<MorphAnchor> entries;
  };
  struct MorphGroup {
    ModelFamily family = ModelFamily::kBagel;
    bool is_post_evict = false;
    std::vector<MorphResSlice> by_res;
  };
  struct ColocResSlice {
    int resolution = 512;
    std::vector<ColocStretchAnchor> entries;
  };
  struct ColocGroup {
    ModelFamily family = ModelFamily::kBagel;
    std::vector<ColocResSlice> by_res;
  };

  void RebuildIndex();
  const MorphGroup* FindMorphGroup(ModelFamily family,
                                   bool is_post_evict) const noexcept;
  const ColocGroup* FindColocGroup(ModelFamily family) const noexcept;
  static bool InterpolateAlpha(const MorphResSlice& slice, double alpha_g,
                               MorphStallEstimate* out) noexcept;
  static double InterpolateColoc(const ColocResSlice& slice,
                                 int colocated_ar_b) noexcept;

  double ref_solo_h2d_gbps_ = 11.04;
  int64_t ref_bagel_expert_bytes_ = 12446LL * kMiB;
  int ref_num_layers_ = 28;
  std::unordered_map<int, int64_t> ref_family_expert_bytes_;
  std::vector<MorphAnchor> morph_anchors_;
  std::vector<ColocStretchAnchor> coloc_anchors_;
  std::vector<MorphGroup> morph_index_;
  std::vector<ColocGroup> coloc_index_;
};

}  // namespace crossfade::control

#endif  // CROSSFADE_CONTROL_TOPOLOGY_ATLAS_H_
