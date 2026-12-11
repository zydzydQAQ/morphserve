// Copyright 2026 Crossfade Authors.

#include "crossfade/control/topology_atlas.h"

#include <algorithm>
#include <cmath>

namespace crossfade::control {

namespace {

inline double SanitizeAlpha(double alpha_g) noexcept {
  return std::isfinite(alpha_g) ? std::clamp(alpha_g, 0.0, 1.0) : 0.0;
}

inline double SanitizeNonNeg(double v) noexcept {
  return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

}  // namespace

// ==================== ClusterTopology ====================

ClusterTopology ClusterTopology::A100Pcie8GpuDefault() {
  return FromMeasurements(8, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0, 19.67,
                          9.98, 1.12);
}

ClusterTopology ClusterTopology::FromMeasurements(
    int world_size, int gpus_per_node, double intra_bw_gbps,
    double socket_bw_gbps, double inter_bw_gbps, double solo_h2d_gbps,
    double agg_h2d_gbps, double intra_handoff_ms, double inter_handoff_ms,
    double intra_cap_gbps, double socket_cap_gbps, double inter_cap_gbps) {
  const int n = std::max(1, world_size);
  const int gpn = std::max(1, gpus_per_node);
  const int half_sz = std::max(1, (gpn >= 2) ? (gpn / 2) : 1);
  const int n_groups = std::max(1, (n + half_sz - 1) / half_sz);

  ClusterTopology out;
  out.num_gpus = n;
  out.gpus_per_node = gpn;
  out.half_groups.reserve(static_cast<size_t>(n_groups));
  for (int gi = 0; gi < n_groups; ++gi) {
    std::vector<int> ids;
    for (int g = gi * half_sz; g < std::min(n, (gi + 1) * half_sz); ++g) {
      ids.push_back(g);
    }
    out.half_groups.push_back(
        PcieHalfGroup{gi, gi % 2, std::move(ids), agg_h2d_gbps, solo_h2d_gbps});
  }
  out.p2p_bw_gbps.assign(static_cast<size_t>(n),
                         std::vector<double>(static_cast<size_t>(n), 0.0));
  for (int s = 0; s < n; ++s) {
    for (int d = 0; d < n; ++d) {
      double bw = 900.0;
      if (s != d) {
        if ((s / gpn) != (d / gpn)) {
          bw = inter_bw_gbps;
        } else if ((s / half_sz) == (d / half_sz)) {
          bw = intra_bw_gbps;
        } else {
          bw = socket_bw_gbps;
        }
      }
      out.p2p_bw_gbps[static_cast<size_t>(s)][static_cast<size_t>(d)] = bw;
    }
  }
  out.intra_half_p2p_cap_gbps =
      std::max(1e-6, (intra_cap_gbps > 0.0) ? intra_cap_gbps : intra_bw_gbps);
  out.cross_half_p2p_cap_gbps =
      std::max(1e-6, (socket_cap_gbps > 0.0) ? socket_cap_gbps : socket_bw_gbps);
  out.inter_node_p2p_cap_gbps =
      std::max(1e-6, (inter_cap_gbps > 0.0) ? inter_cap_gbps : inter_bw_gbps);
  out.intra_node_handoff_ms = std::max(0.0, intra_handoff_ms);
  out.inter_node_handoff_ms = std::max(0.0, inter_handoff_ms);
  return out;
}

const PcieHalfGroup* ClusterTopology::FindHalfGroup(int gpu_id) const noexcept {
  for (const auto& grp : half_groups) {
    if (std::find(grp.gpu_ids.begin(), grp.gpu_ids.end(), gpu_id) !=
        grp.gpu_ids.end()) {
      return &grp;
    }
  }
  return half_groups.empty() ? nullptr : &half_groups.front();
}

int ClusterTopology::NodeOf(int gpu_id) const noexcept {
  return (gpu_id < 0) ? -1 : (gpu_id / std::max(1, gpus_per_node));
}

bool ClusterTopology::SameNode(int gpu_a, int gpu_b) const noexcept {
  return NodeOf(gpu_a) == NodeOf(gpu_b);
}

int ClusterTopology::HalfGroupIdOf(int gpu_id) const noexcept {
  const auto* grp = FindHalfGroup(gpu_id);
  return grp ? grp->group_id : 0;
}

int ClusterTopology::NumaNodeOf(int gpu_id) const noexcept {
  const auto* grp = FindHalfGroup(gpu_id);
  return grp ? grp->numa_node : 0;
}

bool ClusterTopology::SameHalf(int gpu_a, int gpu_b) const noexcept {
  return SameNode(gpu_a, gpu_b) &&
         (HalfGroupIdOf(gpu_a) == HalfGroupIdOf(gpu_b));
}

FabricTier ClusterTopology::Tier(int src_gpu, int dst_gpu) const noexcept {
  if (src_gpu == dst_gpu) return FabricTier::kSelf;
  if (!SameNode(src_gpu, dst_gpu)) return FabricTier::kInterNode;
  return SameHalf(src_gpu, dst_gpu) ? FabricTier::kIntraHalf
                                    : FabricTier::kInterSocket;
}

double ClusterTopology::HandoffMs(int src_gpu, int dst_gpu) const noexcept {
  if (src_gpu == dst_gpu) return 0.0;
  return SameNode(src_gpu, dst_gpu) ? intra_node_handoff_ms
                                    : inter_node_handoff_ms;
}

double ClusterTopology::SoloH2dGbps(int gpu_id) const noexcept {
  const auto* grp = FindHalfGroup(gpu_id);
  return grp ? grp->solo_h2d_gbps : 8.75;
}

double ClusterTopology::EffectiveH2dGbps(int gpu_id,
                                         int active_h2d_same_half) const noexcept {
  const auto* grp = FindHalfGroup(gpu_id);
  if (!grp) return 8.75;
  const double denom = static_cast<double>(std::max(1, active_h2d_same_half));
  return std::max(1e-6, std::min(grp->solo_h2d_gbps,
                                 grp->aggregate_h2d_gbps / denom));
}

double ClusterTopology::EffectiveP2pGbps(int src_gpu, int dst_gpu,
                                         int concurrent_intra_half,
                                         int concurrent_cross_half,
                                         int concurrent_inter_node) const noexcept {
  const FabricTier tier = Tier(src_gpu, dst_gpu);
  if (tier == FabricTier::kSelf) return 900.0;
  double raw = 10.0;
  if (src_gpu >= 0 && dst_gpu >= 0 &&
      static_cast<size_t>(src_gpu) < p2p_bw_gbps.size() &&
      static_cast<size_t>(dst_gpu) < p2p_bw_gbps[static_cast<size_t>(src_gpu)].size()) {
    raw = p2p_bw_gbps[static_cast<size_t>(src_gpu)][static_cast<size_t>(dst_gpu)];
  }
  double cap = intra_half_p2p_cap_gbps;
  if (tier == FabricTier::kIntraHalf) {
    cap = intra_half_p2p_cap_gbps /
          static_cast<double>(std::max(1, concurrent_intra_half));
  } else if (tier == FabricTier::kInterSocket) {
    cap = cross_half_p2p_cap_gbps /
          static_cast<double>(std::max(1, concurrent_cross_half));
  } else {
    cap = inter_node_p2p_cap_gbps /
          static_cast<double>(std::max(1, concurrent_inter_node));
  }
  return std::max(1e-6, std::min(raw, cap));
}

std::vector<int> ClusterTopology::PeerCandidates(int src_gpu,
                                                 bool prefer_same_half) const {
  if (num_gpus <= 0 || src_gpu < 0) return {};
  std::vector<int> peers;
  peers.reserve(static_cast<size_t>(std::max(0, num_gpus - 1)));
  for (int g = 0; g < num_gpus; ++g) {
    if (g != src_gpu) peers.push_back(g);
  }
  if (prefer_same_half) {
    std::sort(peers.begin(), peers.end(), [&](int a, int b) {
      const int ta = static_cast<int>(Tier(src_gpu, a));
      const int tb = static_cast<int>(Tier(src_gpu, b));
      if (ta != tb) return ta < tb;
      const double bwa = EffectiveP2pGbps(src_gpu, a);
      const double bwb = EffectiveP2pGbps(src_gpu, b);
      if (bwa != bwb) return bwa > bwb;
      return a < b;
    });
  }
  return peers;
}

std::unordered_map<int, int> ClusterTopology::GpuToGroupMap() const {
  std::unordered_map<int, int> out;
  for (const auto& grp : half_groups) {
    for (int gid : grp.gpu_ids) out[gid] = grp.group_id;
  }
  return out;
}

// ==================== Analytical Performance Model ====================

MorphStallEstimate PerformanceAtlas::EstimatePipelineAnalytical(
    double alpha_g, bool is_post_evict, int64_t gen_expert_bytes,
    double bw_h2d_gbps, double dit_step1_ms, double map_overhead_ms_full,
    int num_layers) noexcept {
  const double alpha = SanitizeAlpha(alpha_g);
  const double missing_bytes =
      (1.0 - alpha) * static_cast<double>(std::max<int64_t>(0, gen_expert_bytes));
  if (missing_bytes <= 0.0) {
    return MorphStallEstimate{0.0, 0.0, 0.0, 1.0};
  }
  const double eff_bw =
      std::isfinite(bw_h2d_gbps) ? std::max(1e-6, bw_h2d_gbps) : 1e-6;
  const double raw_h2d_ms = (missing_bytes / 1e9) / eff_bw * 1000.0;
  const double map_ms = SanitizeNonNeg(map_overhead_ms_full) * (1.0 - alpha);
  const double layers = static_cast<double>(std::max(1, num_layers));
  const double p = alpha * layers;
  const double m = (1.0 - alpha) * layers;
  if (is_post_evict && p < 1.0) {
    return MorphStallEstimate{raw_h2d_ms, raw_h2d_ms, map_ms, 0.0};
  }
  const double h = raw_h2d_ms / std::max(1e-6, m);
  const double h_head = (m >= 1.0) ? h : raw_h2d_ms;
  const double c_eff = SanitizeNonNeg(dit_step1_ms) / layers;
  const double stall_head = h_head - p * c_eff;
  const double stall_tail = m * h - (p + std::max(0.0, m - 1.0)) * c_eff;
  const double exposed = std::max({0.0, stall_head, stall_tail});
  const double hidden =
      (raw_h2d_ms > 1e-9) ? std::clamp(1.0 - exposed / raw_h2d_ms, 0.0, 1.0) : 1.0;
  return MorphStallEstimate{raw_h2d_ms, exposed, map_ms, hidden};
}

double PerformanceAtlas::DitStepStretchFactor(int colocated_ar_b,
                                              double ar_step_ms,
                                              double tpot_slo_ms,
                                              double dit_layer_ms) noexcept {
  if (colocated_ar_b <= 0) return 1.0;
  const double t_ar = SanitizeNonNeg(ar_step_ms);
  const double d_ar = SanitizeNonNeg(tpot_slo_ms);
  if (t_ar <= 0.0 || d_ar <= 0.0) return 1.0;
  const double t_lay = SanitizeNonNeg(dit_layer_ms);
  const double denom = std::max(t_lay, d_ar - t_ar);
  if (denom <= 1e-9) return 1.0;
  return 1.0 + t_ar / denom;
}

}  // namespace crossfade::control
