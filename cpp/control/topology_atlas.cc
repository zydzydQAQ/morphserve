// Copyright 2026 Crossfade Authors.

#include "topology_atlas.h"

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
  ClusterTopology topo;
  topo.num_gpus = 8;
  topo.gpus_per_node = 8;
  topo.half_groups = {
      PcieHalfGroup{0, 0, {0, 1, 2, 3}, 10.35, 8.75},
      PcieHalfGroup{1, 1, {4, 5, 6, 7}, 10.40, 8.75},
  };
  topo.p2p_bw_gbps.assign(8, std::vector<double>(8, 0.0));
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      if (i == j) {
        topo.p2p_bw_gbps[static_cast<size_t>(i)][static_cast<size_t>(j)] = 900.0;
      } else {
        const bool same = ((i < 4) && (j < 4)) || ((i >= 4) && (j >= 4));
        topo.p2p_bw_gbps[static_cast<size_t>(i)][static_cast<size_t>(j)] =
            same ? 10.6 : 9.55;
      }
    }
  }
  return topo;
}

ClusterTopology ClusterTopology::FromMeasurements(
    int world_size, int gpus_per_node, double intra_bw_gbps,
    double socket_bw_gbps, double inter_bw_gbps, double solo_h2d_gbps,
    double agg_h2d_gbps, double intra_handoff_ms, double inter_handoff_ms) {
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
  out.intra_half_p2p_cap_gbps = std::max(0.5, intra_bw_gbps);
  out.cross_half_p2p_cap_gbps = std::max(0.5, socket_bw_gbps);
  out.inter_node_p2p_cap_gbps = std::max(0.5, inter_bw_gbps);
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
  return std::max(0.5, std::min(grp->solo_h2d_gbps,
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
  return std::max(0.5, std::min(raw, cap));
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

// ==================== PerformanceAtlas ====================

PerformanceAtlas PerformanceAtlas::A100Default() {
  PerformanceAtlas atlas;
  atlas.ref_solo_h2d_gbps_ = 11.04;
  atlas.ref_bagel_expert_bytes_ = 12446LL * kMiB;
  atlas.ref_num_layers_ = 28;

  constexpr double kRawFull = 1182.22;
  constexpr double kMapFull = 11.41;

  std::vector<MorphAnchor> morph = {
      {ModelFamily::kBagel, 1024, 0.00, false, kRawFull, 194.30, kMapFull},
      {ModelFamily::kBagel, 1024, 0.50, false, 0.50 * kRawFull, 48.46, 0.50 * kMapFull},
      {ModelFamily::kBagel, 1024, 1.00, false, 0.00, 0.00, 0.00},
      {ModelFamily::kBagel, 1024, 0.00, true, kRawFull, kRawFull, kMapFull},
      {ModelFamily::kBagel, 1024, 0.50, true, 0.50 * kRawFull, 0.50 * kRawFull, 0.50 * kMapFull},
      {ModelFamily::kBagel, 1024, 0.75, true, 0.25 * kRawFull, 280.90, 0.25 * kMapFull},
      {ModelFamily::kBagel, 1024, 1.00, true, 0.00, 0.00, 0.00},
      {ModelFamily::kBagel, 512, 0.00, false, kRawFull, 967.46, kMapFull},
      {ModelFamily::kBagel, 512, 0.50, false, 0.50 * kRawFull, 339.13, 0.50 * kMapFull},
      {ModelFamily::kBagel, 512, 0.75, false, 0.25 * kRawFull, 37.84, 0.25 * kMapFull},
      {ModelFamily::kBagel, 512, 1.00, false, 0.00, 0.00, 0.00},
      {ModelFamily::kBagel, 512, 0.00, true, kRawFull, kRawFull, kMapFull},
      {ModelFamily::kBagel, 512, 0.50, true, 0.50 * kRawFull, 0.50 * kRawFull, 0.50 * kMapFull},
      {ModelFamily::kBagel, 512, 0.75, true, 0.25 * kRawFull, 0.25 * kRawFull, 0.25 * kMapFull},
      {ModelFamily::kBagel, 512, 1.00, true, 0.00, 0.00, 0.00},
  };
  std::vector<ColocStretchAnchor> coloc = {
      {ModelFamily::kBagel, 512, 0, 1.00},
      {ModelFamily::kBagel, 512, 1, 1.48},
      {ModelFamily::kBagel, 512, 2, 1.54},
      {ModelFamily::kBagel, 512, 4, 1.68},
      {ModelFamily::kBagel, 512, 8, 1.92},
      {ModelFamily::kBagel, 1024, 0, 1.00},
      {ModelFamily::kBagel, 1024, 1, 1.24},
      {ModelFamily::kBagel, 1024, 2, 1.27},
      {ModelFamily::kBagel, 1024, 4, 1.33},
      {ModelFamily::kBagel, 1024, 8, 1.44},
  };
  atlas.ReplaceAnchors(std::move(morph), std::move(coloc));
  return atlas;
}

void PerformanceAtlas::SetRefExpertBytes(ModelFamily family, int64_t bytes) {
  if (bytes > 0) {
    ref_family_expert_bytes_[static_cast<int>(family)] = bytes;
    if (family == ModelFamily::kBagel) ref_bagel_expert_bytes_ = bytes;
  } else {
    ref_family_expert_bytes_.erase(static_cast<int>(family));
  }
}

int64_t PerformanceAtlas::RefExpertBytesFor(ModelFamily family) const noexcept {
  auto it = ref_family_expert_bytes_.find(static_cast<int>(family));
  if (it != ref_family_expert_bytes_.end()) return it->second;
  return (family == ModelFamily::kBagel) ? ref_bagel_expert_bytes_ : 0;
}

void PerformanceAtlas::ReplaceAnchors(
    std::vector<MorphAnchor> morph_anchors,
    std::vector<ColocStretchAnchor> coloc_anchors) {
  morph_anchors_ = std::move(morph_anchors);
  coloc_anchors_ = std::move(coloc_anchors);
  RebuildIndex();
}

void PerformanceAtlas::ReplaceMorphAnchors(
    std::vector<MorphAnchor> morph_anchors) {
  morph_anchors_ = std::move(morph_anchors);
  RebuildIndex();
}

void PerformanceAtlas::ReplaceColocAnchors(
    std::vector<ColocStretchAnchor> coloc_anchors) {
  coloc_anchors_ = std::move(coloc_anchors);
  RebuildIndex();
}

void PerformanceAtlas::RebuildIndex() {
  morph_index_.clear();
  for (MorphAnchor e : morph_anchors_) {
    e.alpha_g = SanitizeAlpha(e.alpha_g);
    e.raw_h2d_ms = SanitizeNonNeg(e.raw_h2d_ms);
    e.exposed_stall_ms = SanitizeNonNeg(e.exposed_stall_ms);
    e.map_ms = SanitizeNonNeg(e.map_ms);

    MorphGroup* grp = nullptr;
    for (auto& g : morph_index_) {
      if (g.family == e.model_family && g.is_post_evict == e.is_post_evict) {
        grp = &g;
        break;
      }
    }
    if (!grp) {
      morph_index_.push_back(MorphGroup{e.model_family, e.is_post_evict, {}});
      grp = &morph_index_.back();
    }
    MorphResSlice* slice = nullptr;
    for (auto& sl : grp->by_res) {
      if (sl.resolution == e.resolution) {
        slice = &sl;
        break;
      }
    }
    if (!slice) {
      grp->by_res.push_back(MorphResSlice{e.resolution, {}});
      slice = &grp->by_res.back();
    }
    slice->entries.push_back(e);
  }
  for (auto& g : morph_index_) {
    std::sort(g.by_res.begin(), g.by_res.end(),
              [](const MorphResSlice& a, const MorphResSlice& b) {
                return a.resolution < b.resolution;
              });
    for (auto& sl : g.by_res) {
      std::sort(sl.entries.begin(), sl.entries.end(),
                [](const MorphAnchor& a, const MorphAnchor& b) {
                  return a.alpha_g < b.alpha_g;
                });
    }
  }

  coloc_index_.clear();
  for (ColocStretchAnchor e : coloc_anchors_) {
    e.step_stretch_factor = std::isfinite(e.step_stretch_factor)
                                ? std::max(1.0, e.step_stretch_factor)
                                : 1.0;
    ColocGroup* grp = nullptr;
    for (auto& g : coloc_index_) {
      if (g.family == e.model_family) {
        grp = &g;
        break;
      }
    }
    if (!grp) {
      coloc_index_.push_back(ColocGroup{e.model_family, {}});
      grp = &coloc_index_.back();
    }
    ColocResSlice* slice = nullptr;
    for (auto& sl : grp->by_res) {
      if (sl.resolution == e.resolution) {
        slice = &sl;
        break;
      }
    }
    if (!slice) {
      grp->by_res.push_back(ColocResSlice{e.resolution, {}});
      slice = &grp->by_res.back();
    }
    slice->entries.push_back(e);
  }
  for (auto& g : coloc_index_) {
    std::sort(g.by_res.begin(), g.by_res.end(),
              [](const ColocResSlice& a, const ColocResSlice& b) {
                return a.resolution < b.resolution;
              });
    for (auto& sl : g.by_res) {
      std::sort(sl.entries.begin(), sl.entries.end(),
                [](const ColocStretchAnchor& a, const ColocStretchAnchor& b) {
                  return a.colocated_ar_b < b.colocated_ar_b;
                });
    }
  }
}

const PerformanceAtlas::MorphGroup* PerformanceAtlas::FindMorphGroup(
    ModelFamily family, bool is_post_evict) const noexcept {
  for (const auto& g : morph_index_) {
    if (g.family == family && g.is_post_evict == is_post_evict) return &g;
  }
  return nullptr;
}

const PerformanceAtlas::ColocGroup* PerformanceAtlas::FindColocGroup(
    ModelFamily family) const noexcept {
  for (const auto& g : coloc_index_) {
    if (g.family == family) return &g;
  }
  return nullptr;
}

bool PerformanceAtlas::InterpolateAlpha(const MorphResSlice& slice,
                                        double alpha_g,
                                        MorphStallEstimate* out) noexcept {
  const auto& pts = slice.entries;
  if (pts.empty()) return false;
  const double a = SanitizeAlpha(alpha_g);
  const MorphAnchor* lo = &pts.front();
  const MorphAnchor* hi = &pts.back();
  if (a <= lo->alpha_g) {
    hi = lo;
  } else if (a >= hi->alpha_g) {
    lo = hi;
  } else {
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      if (a >= pts[i].alpha_g && a <= pts[i + 1].alpha_g) {
        lo = &pts[i];
        hi = &pts[i + 1];
        break;
      }
    }
  }
  const double span = hi->alpha_g - lo->alpha_g;
  const double t =
      (span > 1e-9) ? std::clamp((a - lo->alpha_g) / span, 0.0, 1.0) : 0.0;
  out->raw_h2d_ms = std::max(0.0, lo->raw_h2d_ms * (1.0 - t) + hi->raw_h2d_ms * t);
  out->exposed_stall_ms =
      std::max(0.0, lo->exposed_stall_ms * (1.0 - t) + hi->exposed_stall_ms * t);
  out->map_ms = std::max(0.0, lo->map_ms * (1.0 - t) + hi->map_ms * t);
  out->hidden_frac = (out->raw_h2d_ms > 1e-9)
                         ? std::clamp(1.0 - out->exposed_stall_ms / out->raw_h2d_ms, 0.0, 1.0)
                         : 1.0;
  out->from_atlas = true;
  return true;
}

double PerformanceAtlas::InterpolateColoc(const ColocResSlice& slice,
                                          int colocated_ar_b) noexcept {
  const auto& pts = slice.entries;
  if (pts.empty()) return 1.0;
  if (colocated_ar_b <= pts.front().colocated_ar_b) {
    return pts.front().step_stretch_factor;
  }
  if (colocated_ar_b >= pts.back().colocated_ar_b) {
    return pts.back().step_stretch_factor;
  }
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    if (colocated_ar_b >= pts[i].colocated_ar_b &&
        colocated_ar_b <= pts[i + 1].colocated_ar_b) {
      const double span =
          static_cast<double>(pts[i + 1].colocated_ar_b - pts[i].colocated_ar_b);
      const double t =
          (span > 1e-9)
              ? static_cast<double>(colocated_ar_b - pts[i].colocated_ar_b) / span
              : 0.0;
      return pts[i].step_stretch_factor * (1.0 - t) +
             pts[i + 1].step_stretch_factor * t;
    }
  }
  return pts.back().step_stretch_factor;
}

MorphStallEstimate PerformanceAtlas::EstimatePipelineAnalytical(
    double alpha_g, bool is_post_evict, int64_t gen_expert_bytes,
    double bw_h2d_gbps, double dit_step1_ms, double map_overhead_ms_full,
    double overlap_efficiency, int num_layers) noexcept {
  const double alpha = SanitizeAlpha(alpha_g);
  const double missing_bytes =
      (1.0 - alpha) * static_cast<double>(std::max<int64_t>(0, gen_expert_bytes));
  if (missing_bytes <= 0.0) {
    return MorphStallEstimate{0.0, 0.0, 0.0, 1.0, false};
  }
  const double eff_bw = std::isfinite(bw_h2d_gbps) ? std::max(0.1, bw_h2d_gbps) : 0.1;
  const double raw_h2d_ms = (missing_bytes / 1e9) / eff_bw * 1000.0;
  const double map_ms = SanitizeNonNeg(map_overhead_ms_full) * (1.0 - alpha);
  const double layers = static_cast<double>(std::max(1, num_layers));
  const double p = alpha * layers;
  const double m = (1.0 - alpha) * layers;
  if (is_post_evict && p < 1.0) {
    return MorphStallEstimate{raw_h2d_ms, raw_h2d_ms, map_ms, 0.0, false};
  }
  const double h = raw_h2d_ms / std::max(1e-6, m);
  const double h_head = (m >= 1.0) ? h : raw_h2d_ms;
  const double c_eff =
      SanitizeNonNeg(overlap_efficiency) * (SanitizeNonNeg(dit_step1_ms) / layers);
  const double stall_head = h_head - p * c_eff;
  const double stall_tail = m * h - (p + std::max(0.0, m - 1.0)) * c_eff;
  const double exposed = std::max({0.0, stall_head, stall_tail});
  const double hidden =
      (raw_h2d_ms > 1e-9) ? std::clamp(1.0 - exposed / raw_h2d_ms, 0.0, 1.0) : 1.0;
  return MorphStallEstimate{raw_h2d_ms, exposed, map_ms, hidden, false};
}

MorphStallEstimate PerformanceAtlas::EstimateMorphStall(
    ModelFamily family, int resolution, double alpha_g, bool is_post_evict,
    int64_t gen_expert_bytes, double bw_h2d_gbps, double dit_step1_ms,
    double map_overhead_ms_full, double overlap_efficiency,
    int num_layers) const noexcept {
  const double alpha = SanitizeAlpha(alpha_g);
  if (alpha >= 1.0 - 1e-9 || gen_expert_bytes <= 0) {
    return MorphStallEstimate{0.0, 0.0, 0.0, 1.0, true};
  }
  const int64_t ref_bytes = RefExpertBytesFor(family);
  const bool bytes_match =
      (ref_bytes > 0)
          ? (std::abs(static_cast<double>(gen_expert_bytes - ref_bytes)) /
                 static_cast<double>(ref_bytes) <=
             0.05)
          : (family != ModelFamily::kBagel);
  const bool bw_match =
      std::isfinite(bw_h2d_gbps) && (ref_solo_h2d_gbps_ > 0.0) &&
      (std::abs(bw_h2d_gbps - ref_solo_h2d_gbps_) / ref_solo_h2d_gbps_ <= 0.30);

  if (bytes_match && bw_match) {
    if (const MorphGroup* grp = FindMorphGroup(family, is_post_evict);
        grp != nullptr && !grp->by_res.empty()) {
      const auto& slices = grp->by_res;
      size_t lo_idx = 0;
      size_t hi_idx = slices.size() - 1;
      if (resolution <= slices.front().resolution) {
        hi_idx = 0;
      } else if (resolution >= slices.back().resolution) {
        lo_idx = hi_idx;
      } else {
        for (size_t i = 0; i + 1 < slices.size(); ++i) {
          if (resolution >= slices[i].resolution &&
              resolution <= slices[i + 1].resolution) {
            lo_idx = i;
            hi_idx = i + 1;
            break;
          }
        }
      }
      MorphStallEstimate est_lo{};
      MorphStallEstimate est_hi{};
      if (InterpolateAlpha(slices[lo_idx], alpha, &est_lo) &&
          InterpolateAlpha(slices[hi_idx], alpha, &est_hi)) {
        const double r_span = static_cast<double>(
            slices[hi_idx].resolution - slices[lo_idx].resolution);
        const double rt =
            (r_span > 1e-9)
                ? std::clamp(
                      static_cast<double>(resolution - slices[lo_idx].resolution) /
                          r_span,
                      0.0, 1.0)
                : 0.0;
        MorphStallEstimate est;
        const double raw0 =
            est_lo.raw_h2d_ms * (1.0 - rt) + est_hi.raw_h2d_ms * rt;
        const double stall0 =
            est_lo.exposed_stall_ms * (1.0 - rt) + est_hi.exposed_stall_ms * rt;
        est.map_ms = est_lo.map_ms * (1.0 - rt) + est_hi.map_ms * rt;
        const double bw_scale = ref_solo_h2d_gbps_ / std::max(0.1, bw_h2d_gbps);
        est.raw_h2d_ms = raw0 * bw_scale;
        est.exposed_stall_ms =
            std::clamp(stall0 + raw0 * (bw_scale - 1.0), 0.0, est.raw_h2d_ms);
        est.hidden_frac = (est.raw_h2d_ms > 1e-9)
                              ? std::clamp(1.0 - est.exposed_stall_ms / est.raw_h2d_ms, 0.0, 1.0)
                              : 1.0;
        est.from_atlas = true;
        return est;
      }
    }
  }

  return EstimatePipelineAnalytical(
      alpha, is_post_evict, gen_expert_bytes, bw_h2d_gbps, dit_step1_ms,
      map_overhead_ms_full, overlap_efficiency, num_layers);
}

double PerformanceAtlas::DitStepStretchFactor(ModelFamily family, int resolution,
                                              int colocated_ar_b) const noexcept {
  if (colocated_ar_b <= 0) return 1.0;
  const ColocGroup* grp = FindColocGroup(family);
  if (grp == nullptr || grp->by_res.empty()) {
    const double b = static_cast<double>(colocated_ar_b);
    const double base_pen = (resolution >= 1024) ? 0.22 : 0.44;
    return 1.0 + base_pen * (1.0 + 0.14 * std::log2(b));
  }
  const auto& slices = grp->by_res;
  if (resolution <= slices.front().resolution) {
    return InterpolateColoc(slices.front(), colocated_ar_b);
  }
  if (resolution >= slices.back().resolution) {
    return InterpolateColoc(slices.back(), colocated_ar_b);
  }
  size_t lo_idx = 0;
  size_t hi_idx = slices.size() - 1;
  for (size_t i = 0; i + 1 < slices.size(); ++i) {
    if (resolution >= slices[i].resolution &&
        resolution <= slices[i + 1].resolution) {
      lo_idx = i;
      hi_idx = i + 1;
      break;
    }
  }
  const double f_lo = InterpolateColoc(slices[lo_idx], colocated_ar_b);
  const double f_hi = InterpolateColoc(slices[hi_idx], colocated_ar_b);
  const double span =
      static_cast<double>(slices[hi_idx].resolution - slices[lo_idx].resolution);
  const double rt =
      (span > 1e-9)
          ? static_cast<double>(resolution - slices[lo_idx].resolution) / span
          : 0.0;
  return f_lo * (1.0 - rt) + f_hi * rt;
}

}  // namespace crossfade::control
