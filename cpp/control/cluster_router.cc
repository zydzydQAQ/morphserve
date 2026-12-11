// Copyright 2026 Crossfade Authors.

#include "cluster_router.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace crossfade::control {

namespace {

inline int PosMod(int x, int m) noexcept {
  if (m <= 1) return 0;
  const int r = x % m;
  return (r < 0) ? (r + m) : r;
}

inline double SafeNonNeg(double v) noexcept {
  return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

inline double SafeAlpha(double a) noexcept {
  return std::isfinite(a) ? std::clamp(a, 0.0, 1.0) : 0.0;
}

inline double Round3(double v) noexcept {
  return std::isfinite(v) ? (std::round(v * 1000.0) / 1000.0) : v;
}

template <typename T>
T VecGet(const std::vector<T>& v, int idx, T def) noexcept {
  return (idx >= 0 && static_cast<size_t>(idx) < v.size())
             ? v[static_cast<size_t>(idx)]
             : def;
}

}  // namespace

// ==================== H2dTimeline ====================

void ClusterRouter::H2dTimeline::Reset(
    const std::unordered_map<int, int>& gpu_to_group, int max_concurrent) {
  gpu_to_group_ = gpu_to_group;
  busy_until_ms_.clear();
  const size_t slots = static_cast<size_t>(std::max(1, max_concurrent));
  for (const auto& [gpu, gid] : gpu_to_group_) {
    (void)gpu;
    busy_until_ms_[gid].assign(slots, 0.0);
  }
}

double ClusterRouter::H2dTimeline::PredictedWaitMs(int gpu_id,
                                                   double now_ms) const noexcept {
  auto git = gpu_to_group_.find(gpu_id);
  if (git == gpu_to_group_.end()) return 0.0;
  auto sit = busy_until_ms_.find(git->second);
  if (sit == busy_until_ms_.end() || sit->second.empty()) return 0.0;
  const double safe_now = std::isfinite(now_ms) ? now_ms : 0.0;
  const double earliest = *std::min_element(sit->second.begin(), sit->second.end());
  return std::max(0.0, earliest - safe_now);
}

double ClusterRouter::H2dTimeline::ReserveSlot(int gpu_id, double duration_ms,
                                               double now_ms) noexcept {
  auto git = gpu_to_group_.find(gpu_id);
  if (git == gpu_to_group_.end()) return 0.0;
  auto sit = busy_until_ms_.find(git->second);
  if (sit == busy_until_ms_.end() || sit->second.empty()) return 0.0;
  const double safe_now = std::isfinite(now_ms) ? now_ms : 0.0;
  const double safe_dur = SafeNonNeg(duration_ms);
  auto min_it = std::min_element(sit->second.begin(), sit->second.end());
  const double start_ms = std::max(safe_now, *min_it);
  *min_it = start_ms + safe_dur;
  return start_ms - safe_now;
}

// ==================== ClusterRouter ====================

ClusterRouter::ClusterRouter(ClusterTopology topology, PerformanceAtlas atlas,
                             RouterConfig config)
    : topology_(std::move(topology)),
      atlas_(atlas),
      config_(config) {
  h2d_timeline_.Reset(topology_.GpuToGroupMap(),
                      config_.max_concurrent_h2d_per_half);
  const int n = std::max(1, topology_.num_gpus);
  InitWorkers(std::vector<WorkerRole>(static_cast<size_t>(n), WorkerRole::kHybrid),
              std::vector<double>(static_cast<size_t>(n), 1.0),
              std::vector<int64_t>(static_cast<size_t>(n), 16LL * kGiB));
}

void ClusterRouter::InitWorkers(const std::vector<WorkerRole>& roles,
                                const std::vector<double>& initial_alphas,
                                const std::vector<int64_t>& kv_free_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  const int n = std::max(1, topology_.num_gpus);
  workers_.assign(static_cast<size_t>(n), WorkerState{});
  raw_kv_free_bytes_.assign(static_cast<size_t>(n), 16LL * kGiB);
  inflight_kv_reserved_.assign(static_cast<size_t>(n), 0);
  last_telemetry_seq_.assign(static_cast<size_t>(n), -1);
  static_und_ranks_.clear();
  static_gen_ranks_.clear();
  for (int g = 0; g < n; ++g) {
    const size_t idx = static_cast<size_t>(g);
    const WorkerRole r = VecGet(roles, g, WorkerRole::kHybrid);
    const double alpha = SafeAlpha(VecGet(initial_alphas, g, 1.0));
    const int64_t raw_b =
        std::max<int64_t>(0, VecGet<int64_t>(kv_free_bytes, g, int64_t{16} * kGiB));
    workers_[idx].gpu_id = g;
    workers_[idx].role = r;
    workers_[idx].expert_alpha = alpha;
    workers_[idx].kv_free_bytes = raw_b;
    raw_kv_free_bytes_[idx] = raw_b;
    if (r == WorkerRole::kUnd) static_und_ranks_.push_back(g);
    if (r == WorkerRole::kGen) static_gen_ranks_.push_back(g);
  }
  h2d_timeline_.Reset(topology_.GpuToGroupMap(),
                      config_.max_concurrent_h2d_per_half);
  active_intra_half_p2p_.clear();
  active_inter_socket_p2p_.clear();
  active_inter_node_p2p_ = 0;
  active_h2d_per_half_.clear();
  rr_cursor_ = 0;
}

bool ClusterRouter::GetWorkerState(int gpu_id, WorkerState* out) const noexcept {
  if (!out || gpu_id < 0) return false;
  std::lock_guard<std::mutex> lock(mu_);
  if (static_cast<size_t>(gpu_id) >= workers_.size()) return false;
  *out = workers_[static_cast<size_t>(gpu_id)];
  return true;
}

void ClusterRouter::UpdateTelemetry(int gpu_id,
                                    std::optional<double> expert_alpha,
                                    std::optional<int64_t> kv_free_bytes,
                                    std::optional<int64_t> telemetry_seq) {
  if (gpu_id < 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  const size_t idx = static_cast<size_t>(gpu_id);
  if (idx >= workers_.size()) return;
  if (telemetry_seq.has_value()) {
    if (*telemetry_seq < last_telemetry_seq_[idx]) return;
    last_telemetry_seq_[idx] = *telemetry_seq;
  }
  if (expert_alpha.has_value() && std::isfinite(*expert_alpha)) {
    const double a = SafeAlpha(*expert_alpha);
    if (a < workers_[idx].expert_alpha - 1e-4) {
      workers_[idx].post_evict = true;
    } else if (a >= 0.999) {
      workers_[idx].post_evict = false;
    }
    workers_[idx].expert_alpha = a;
  }
  if (kv_free_bytes.has_value()) {
    const int64_t raw_b = std::max<int64_t>(0, *kv_free_bytes);
    raw_kv_free_bytes_[idx] = raw_b;
    workers_[idx].kv_free_bytes =
        std::max<int64_t>(0, raw_b - inflight_kv_reserved_[idx]);
  }
}

void ClusterRouter::SetColocatedArCount(int gpu_id, int count) {
  if (gpu_id < 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (static_cast<size_t>(gpu_id) < workers_.size()) {
    workers_[static_cast<size_t>(gpu_id)].colocated_ar_b = std::max(0, count);
  }
}

void ClusterRouter::SetActiveDit(int gpu_id, int resolution,
                                 double remaining_ms) {
  if (gpu_id < 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (static_cast<size_t>(gpu_id) < workers_.size()) {
    workers_[static_cast<size_t>(gpu_id)].active_dit_resolution =
        std::max(0, resolution);
    workers_[static_cast<size_t>(gpu_id)].active_dit_remaining_ms =
        SafeNonNeg(remaining_ms);
  }
}

void ClusterRouter::BeginP2pTransfer(int src_gpu, int dst_gpu) {
  const FabricTier tier = topology_.Tier(src_gpu, dst_gpu);
  if (tier == FabricTier::kSelf) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (tier == FabricTier::kIntraHalf) {
    ++active_intra_half_p2p_[topology_.HalfGroupIdOf(src_gpu)];
  } else if (tier == FabricTier::kInterSocket) {
    ++active_inter_socket_p2p_[topology_.NodeOf(src_gpu)];
  } else {
    ++active_inter_node_p2p_;
  }
}

void ClusterRouter::EndP2pTransfer(int src_gpu, int dst_gpu) {
  const FabricTier tier = topology_.Tier(src_gpu, dst_gpu);
  if (tier == FabricTier::kSelf) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (tier == FabricTier::kIntraHalf) {
    auto it = active_intra_half_p2p_.find(topology_.HalfGroupIdOf(src_gpu));
    if (it != active_intra_half_p2p_.end() && it->second > 0) --it->second;
  } else if (tier == FabricTier::kInterSocket) {
    auto it = active_inter_socket_p2p_.find(topology_.NodeOf(src_gpu));
    if (it != active_inter_socket_p2p_.end() && it->second > 0) --it->second;
  } else if (active_inter_node_p2p_ > 0) {
    --active_inter_node_p2p_;
  }
}

void ClusterRouter::BeginH2dTransfer(int gpu_id) {
  if (gpu_id < 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  ++active_h2d_per_half_[topology_.HalfGroupIdOf(gpu_id)];
}

void ClusterRouter::EndH2dTransfer(int gpu_id) {
  if (gpu_id < 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  auto it = active_h2d_per_half_.find(topology_.HalfGroupIdOf(gpu_id));
  if (it != active_h2d_per_half_.end() && it->second > 0) --it->second;
}

int ClusterRouter::ActiveP2pLocked(int src_gpu, int dst_gpu) const noexcept {
  const FabricTier tier = topology_.Tier(src_gpu, dst_gpu);
  if (tier == FabricTier::kSelf) return 0;
  if (tier == FabricTier::kIntraHalf) {
    auto it = active_intra_half_p2p_.find(topology_.HalfGroupIdOf(src_gpu));
    return (it != active_intra_half_p2p_.end()) ? std::max(0, it->second) : 0;
  }
  if (tier == FabricTier::kInterSocket) {
    auto it = active_inter_socket_p2p_.find(topology_.NodeOf(src_gpu));
    return (it != active_inter_socket_p2p_.end()) ? std::max(0, it->second) : 0;
  }
  return std::max(0, active_inter_node_p2p_);
}

int ClusterRouter::ActiveH2dLocked(int gpu_id) const noexcept {
  if (gpu_id < 0) return 0;
  auto it = active_h2d_per_half_.find(topology_.HalfGroupIdOf(gpu_id));
  return (it != active_h2d_per_half_.end()) ? std::max(0, it->second) : 0;
}

int ClusterRouter::ActiveP2pCount(int src_gpu, int dst_gpu) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return ActiveP2pLocked(src_gpu, dst_gpu);
}

int ClusterRouter::ActiveH2dCount(int gpu_id) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return ActiveH2dLocked(gpu_id);
}

double ClusterRouter::EffectiveP2pWithContentionLocked(
    int src_gpu, int dst_gpu) const noexcept {
  const FabricTier tier = topology_.Tier(src_gpu, dst_gpu);
  const int conc = ActiveP2pLocked(src_gpu, dst_gpu) + 1;
  return topology_.EffectiveP2pGbps(
      src_gpu, dst_gpu,
      (tier == FabricTier::kIntraHalf) ? conc : 1,
      (tier == FabricTier::kInterSocket) ? conc : 1,
      (tier == FabricTier::kInterNode) ? conc : 1);
}

int ClusterRouter::ProspectiveH2dConcurrencyLocked(int gpu_id) const noexcept {
  if (config_.use_h2d_pacer && config_.max_concurrent_h2d_per_half <= 1) {
    return 1;
  }
  const int raw = ActiveH2dLocked(gpu_id) + 1;
  if (config_.use_h2d_pacer && config_.max_concurrent_h2d_per_half > 1) {
    return std::min(config_.max_concurrent_h2d_per_half, raw);
  }
  return raw;
}

void ClusterRouter::RecordMapSample(double map_ms, double missing_frac) {
  if (!std::isfinite(map_ms) || map_ms < 0.0) return;
  if (!std::isfinite(missing_frac) || missing_frac <= 1e-4) return;
  const double full_ms = map_ms / std::clamp(missing_frac, 1e-4, 1.0);
  if (!std::isfinite(full_ms) || full_ms < 0.0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (!map_overhead_init_) {
    map_overhead_ms_full_ = full_ms;
    map_overhead_init_ = true;
  } else {
    map_overhead_ms_full_ = 0.875 * map_overhead_ms_full_ + 0.125 * full_ms;
  }
}

double ClusterRouter::EstimatedFullMapMs() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return map_overhead_ms_full_;
}

void ClusterRouter::SetArTdmParams(double ar_a_ms, double ar_b_ms,
                                   double tpot_slo_ms) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  ar_a_ms_ = SafeNonNeg(ar_a_ms);
  ar_b_ms_ = SafeNonNeg(ar_b_ms);
  ar_tpot_slo_ms_ = SafeNonNeg(tpot_slo_ms);
}

int ClusterRouter::SelectInitialGpu(const InitialPlaceRequest& req) {
  std::lock_guard<std::mutex> lock(mu_);
  const int n = static_cast<int>(workers_.size());
  if (n <= 0) return 0;
  const int64_t min_kv_bytes = std::max<int64_t>(0, req.min_kv_bytes);
  const int cur = rr_cursor_;
  auto finish = [&](int chosen) {
    rr_cursor_ = (chosen + 1) % n;
    return chosen;
  };
  auto is_busy = [&](int g) { return VecGet(req.gpu_busy, g, 0) != 0; };
  auto dit_cnt = [&](int g) { return VecGet(req.active_dit_ranks, g, 0); };
  auto pre_cnt = [&](int g) { return VecGet(req.active_preemptions, g, 0); };
  auto eff_queue_ms = [&](int g) {
    if (g >= 0 && static_cast<size_t>(g) < req.feasible_queue_wait_ms.size() &&
        req.feasible_queue_wait_ms[static_cast<size_t>(g)] >= 0.0) {
      return SafeNonNeg(req.feasible_queue_wait_ms[static_cast<size_t>(g)]);
    }
    return SafeNonNeg(workers_[static_cast<size_t>(g)].queue_wait_ms);
  };

  if ((config_.routing_mode == RoutingMode::kStaticFission ||
       config_.routing_mode == RoutingMode::kTwoStageShm) &&
      !static_und_ranks_.empty()) {
    std::vector<int> cands = static_und_ranks_;
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
      auto key = [&](int g) {
        const auto& w = workers_[static_cast<size_t>(g)];
        return std::make_tuple(w.kv_free_bytes >= min_kv_bytes ? 0 : 1,
                               SafeNonNeg(w.queue_wait_ms), is_busy(g),
                               PosMod(g - cur, n));
      };
      return key(a) < key(b);
    });
    return finish(cands.front());
  }

  const bool is_ar_first = (req.modality == ModalityPlan::kArOnly ||
                            req.modality == ModalityPlan::kCotThenDit);
  if (is_ar_first) {
    const bool is_ar_only = (req.modality == ModalityPlan::kArOnly);
    std::vector<int> idle;
    for (int g = 0; g < n; ++g) {
      const auto& w = workers_[static_cast<size_t>(g)];
      if (!is_busy(g) && SafeNonNeg(w.queue_wait_ms) <= 0.0 &&
          w.kv_free_bytes >= min_kv_bytes) {
        idle.push_back(g);
      }
    }
    if (!idle.empty()) {
      const bool prefer_high_alpha =
          (!is_ar_only && config_.routing_mode == RoutingMode::kDualPath &&
           req.arch != CptgArch::kBridgeMllmDit);
      std::sort(idle.begin(), idle.end(), [&](int a, int b) {
        auto key = [&](int g) {
          const double alpha = SafeAlpha(workers_[static_cast<size_t>(g)].expert_alpha);
          const double prio = prefer_high_alpha ? (1.0 - alpha) : alpha;
          return std::make_tuple(prio, PosMod(g - cur, n));
        };
        return key(a) < key(b);
      });
      return finish(idle.front());
    }
    if (req.preemptive) {
      std::vector<int> elig;
      for (int g = 0; g < n; ++g) {
        if (pre_cnt(g) < req.max_preemptions_per_gpu &&
            workers_[static_cast<size_t>(g)].kv_free_bytes >= min_kv_bytes) {
          elig.push_back(g);
        }
      }
      if (!elig.empty()) {
        std::sort(elig.begin(), elig.end(), [&](int a, int b) {
          auto key = [&](int g) {
            const int d_cnt = dit_cnt(g);
            const int dit_h =
                (d_cnt <= 0) ? 0 : std::max(0, VecGet(req.active_dit_height, g, 0));
            const double alpha =
                SafeAlpha(workers_[static_cast<size_t>(g)].expert_alpha);
            return std::make_tuple(pre_cnt(g), dit_h, eff_queue_ms(g),
                                   is_ar_only ? alpha : 0.0,
                                   PosMod(g - cur, n));
          };
          return key(a) < key(b);
        });
        return finish(elig.front());
      }
    }
  }

  std::vector<int> cands(static_cast<size_t>(n));
  for (int g = 0; g < n; ++g) cands[static_cast<size_t>(g)] = g;
  std::sort(cands.begin(), cands.end(), [&](int a, int b) {
    auto key = [&](int g) {
      const auto& w = workers_[static_cast<size_t>(g)];
      double alpha_key = 0.0;
      if (config_.routing_mode == RoutingMode::kDualPath) {
        const double alpha = SafeAlpha(w.expert_alpha);
        alpha_key = (req.arch == CptgArch::kBridgeMllmDit) ? alpha : (1.0 - alpha);
      }
      return std::make_tuple(w.kv_free_bytes >= min_kv_bytes ? 0 : 1,
                             eff_queue_ms(g), is_busy(g), alpha_key,
                             PosMod(g - cur, n));
    };
    return key(a) < key(b);
  });
  return finish(cands.front());
}

int ClusterRouter::SelectOomRetryGpu(int failed_gpu,
                                     const std::vector<int>& gpu_busy,
                                     int64_t min_kv_bytes) const {
  std::lock_guard<std::mutex> lock(mu_);
  const int n = static_cast<int>(workers_.size());
  const int64_t min_kv = std::max<int64_t>(0, min_kv_bytes);
  std::vector<int> cands;
  if ((config_.routing_mode == RoutingMode::kStaticFission ||
       config_.routing_mode == RoutingMode::kTwoStageShm) &&
      !static_und_ranks_.empty()) {
    for (int g : static_und_ranks_) {
      if (g != failed_gpu) cands.push_back(g);
    }
    if (cands.empty()) return static_und_ranks_.front();
  } else {
    for (int g = 0; g < n; ++g) {
      if (g != failed_gpu) cands.push_back(g);
    }
    if (cands.empty()) return failed_gpu;
  }
  std::sort(cands.begin(), cands.end(), [&](int a, int b) {
    auto key = [&](int g) {
      const auto& w = workers_[static_cast<size_t>(g)];
      return std::make_tuple(w.kv_free_bytes >= min_kv ? 0 : 1,
                             SafeNonNeg(w.queue_wait_ms),
                             VecGet(gpu_busy, g, 0) != 0,
                             -w.kv_free_bytes, g);
    };
    return key(a) < key(b);
  });
  return cands.front();
}

double ClusterRouter::StretchedQueueWaitMsLocked(
    const TransitionRequest& req, const WorkerState& w) const noexcept {
  const double q_wait = SafeNonNeg(w.queue_wait_ms);
  if (q_wait <= 0.0) return 0.0;
  double stretch = 1.0;
  if (w.colocated_ar_b > 0 && ar_a_ms_ > 0.0 && ar_tpot_slo_ms_ > 0.0) {
    const double t_ar =
        ar_a_ms_ + ar_b_ms_ * static_cast<double>(std::max(0, w.colocated_ar_b - 1));
    const double layers = static_cast<double>(std::max(1, req.num_layers));
    const double t_lay = SafeNonNeg(req.dit_step1_ms) / layers;
    stretch = PerformanceAtlas::DitStepStretchFactor(
        w.colocated_ar_b, t_ar, ar_tpot_slo_ms_, t_lay);
  }
  const double one_dit_ms =
      SafeNonNeg(req.dit_step1_ms) * static_cast<double>(std::max(1, req.dit_total_steps));
  const double rem_ms = SafeNonNeg(w.active_dit_remaining_ms);
  const double active_dit_ms =
      (rem_ms > 0.0) ? std::min(q_wait, rem_ms)
                     : ((one_dit_ms > 0.0) ? std::min(q_wait, one_dit_ms) : q_wait);
  return q_wait + active_dit_ms * std::max(0.0, stretch - 1.0);
}

std::pair<double, double> ClusterRouter::EvalPathBLocked(
    const TransitionRequest& req, const WorkerState& src_w,
    double now_ms) const noexcept {
  const double eff_q = StretchedQueueWaitMsLocked(req, src_w);
  const double local_q = std::max(0.0, eff_q - SafeNonNeg(req.src_hold_credit_ms));
  const double alpha = SafeAlpha(src_w.expert_alpha);
  if ((1.0 - alpha) * static_cast<double>(std::max<int64_t>(0, req.gen_expert_bytes)) <=
      0.0) {
    return {Round3(local_q), topology_.SoloH2dGbps(src_w.gpu_id)};
  }
  const double h2d_wait_ms =
      config_.use_h2d_pacer ? h2d_timeline_.PredictedWaitMs(src_w.gpu_id, now_ms)
                            : 0.0;
  const int active = ProspectiveH2dConcurrencyLocked(src_w.gpu_id);
  const double bw_h2d = topology_.EffectiveH2dGbps(src_w.gpu_id, active);
  const int num_layers = std::max(1, req.num_layers);
  const MorphStallEstimate est = PerformanceAtlas::EstimatePipelineAnalytical(
      alpha, src_w.post_evict, req.gen_expert_bytes, bw_h2d, req.dit_step1_ms,
      map_overhead_ms_full_, num_layers);
  return {Round3(local_q + h2d_wait_ms + est.map_ms + est.exposed_stall_ms),
          Round3(bw_h2d)};
}

std::pair<double, double> ClusterRouter::EvalPathALocked(
    const TransitionRequest& req, const WorkerState& src_w,
    const WorkerState& dst_w, double now_ms) const noexcept {
  const double inf = std::numeric_limits<double>::infinity();
  if (dst_w.gpu_id == src_w.gpu_id) return {inf, 0.0};
  const double state_bytes =
      static_cast<double>(std::max<int64_t>(0, req.EffectiveStateBytes()));

  // Physical Invariant 1: destination must hold capacity for incoming state.
  if (static_cast<double>(dst_w.kv_free_bytes) < state_bytes) {
    return {inf, 0.0};
  }

  const FabricTier tier = topology_.Tier(src_w.gpu_id, dst_w.gpu_id);
  if (tier == FabricTier::kInterSocket && !config_.allow_cross_half_ship) {
    return {inf, 0.0};
  }
  if (tier == FabricTier::kInterNode && !config_.allow_inter_node_ship) {
    return {inf, 0.0};
  }

  // Physical Invariant 2: closed-form Eq. (4) contention-aware transfer + peer cost.
  const double bw_p2p = EffectiveP2pWithContentionLocked(src_w.gpu_id, dst_w.gpu_id);
  const double handoff = config_.state_handoff_ms_override.value_or(
      topology_.HandoffMs(src_w.gpu_id, dst_w.gpu_id));
  const double xfer_ms = (state_bytes / 1e9) / bw_p2p * 1000.0 + handoff;
  const double dst_q_ms = StretchedQueueWaitMsLocked(req, dst_w);

  double dst_morph_ms = 0.0;
  if (SafeAlpha(dst_w.expert_alpha) < 1.0) {
    WorkerState probe = dst_w;
    probe.queue_wait_ms = 0.0;
    dst_morph_ms = EvalPathBLocked(req, probe, now_ms).first;
  }
  return {Round3(xfer_ms + dst_q_ms + dst_morph_ms), Round3(bw_p2p)};
}

int ClusterRouter::SelectStaticGenLocked(
    const TransitionRequest& req, const std::vector<WorkerState>& eval_w,
    const std::vector<int>& gpu_busy) const noexcept {
  if (static_gen_ranks_.empty()) return req.src_gpu;
  const int64_t need_b = std::max<int64_t>(0, req.EffectiveStateBytes());
  const double state_b = static_cast<double>(need_b);
  const bool is_shm = (config_.routing_mode == RoutingMode::kTwoStageShm);

  int best = static_gen_ranks_.front();
  auto key_of = [&](int g) {
    const auto& wg = eval_w[static_cast<size_t>(g)];
    const double wg_q = SafeNonNeg(wg.queue_wait_ms);
    const int same_n = topology_.SameNode(req.src_gpu, g) ? 0 : 1;
    const int kv_ok = (wg.kv_free_bytes >= need_b) ? 0 : 1;
    const int busy = (VecGet(gpu_busy, g, 0) != 0) ? 1 : 0;
    const int tr = static_cast<int>(topology_.Tier(req.src_gpu, g));
    if (is_shm) {
      return std::make_tuple(same_n, kv_ok, Round3(wg_q), busy, tr, g);
    }
    const double bw = std::max(1e-6, EffectiveP2pWithContentionLocked(req.src_gpu, g));
    const double t_ship =
        (state_b / 1e9) / bw * 1000.0 + topology_.HandoffMs(req.src_gpu, g);
    return std::make_tuple(same_n, kv_ok, Round3(t_ship + wg_q), tr, busy, g);
  };
  for (int g : static_gen_ranks_) {
    if (key_of(g) < key_of(best)) best = g;
  }
  return best;
}

RouteDecision ClusterRouter::DecideDualPathLocked(
    const TransitionRequest& req,
    const std::vector<WorkerState>& eval_w) const noexcept {
  const auto& src_w = eval_w[static_cast<size_t>(req.src_gpu)];
  const auto [t_morph_ms, h2d_bw] = EvalPathBLocked(req, src_w, req.now_ms);
  double t_morph_zero_ms = t_morph_ms;
  if (req.src_lock_held) {
    WorkerState zero_w = src_w;
    zero_w.queue_wait_ms = 0.0;
    t_morph_zero_ms = EvalPathBLocked(req, zero_w, req.now_ms).first;
  }

  int best_dst = req.src_gpu;
  double best_ship_ms = std::numeric_limits<double>::infinity();
  double best_p2p_bw = 0.0;
  bool ship_wins = false;
  double best_any_ship = std::numeric_limits<double>::infinity();

  for (int cand_id : topology_.PeerCandidates(req.src_gpu, true)) {
    if (cand_id < 0 || static_cast<size_t>(cand_id) >= eval_w.size()) continue;
    const auto& dst_w = eval_w[static_cast<size_t>(cand_id)];
    const auto [t_ship, bw_p2p] = EvalPathALocked(req, src_w, dst_w, req.now_ms);
    if (t_ship < best_any_ship) best_any_ship = t_ship;

    const double local_thresh = req.src_lock_held ? t_morph_zero_ms : t_morph_ms;
    if (t_ship < local_thresh && t_ship < best_ship_ms) {
      best_ship_ms = t_ship;
      best_dst = cand_id;
      best_p2p_bw = bw_p2p;
      ship_wins = true;
    }
  }

  const double reported_morph = req.src_lock_held ? t_morph_zero_ms : t_morph_ms;
  RouteDecision dec;
  dec.src_gpu = req.src_gpu;
  if (ship_wins) {
    dec.path = RoutePath::kStateShip;
    dec.ship_mode = ShipMode::kNcclDual;
    dec.dst_gpu = best_dst;
    dec.t_ship_ms = best_ship_ms;
    dec.t_morph_ms = reported_morph;
    dec.chosen_cost_ms = best_ship_ms;
    dec.selected_bw_gbps = best_p2p_bw;
    dec.hop_tier = topology_.Tier(req.src_gpu, best_dst);
  } else {
    dec.path = RoutePath::kInPlaceMorph;
    dec.ship_mode = ShipMode::kNone;
    dec.dst_gpu = req.src_gpu;
    dec.t_ship_ms = (best_any_ship < 1e12) ? best_any_ship : -1.0;
    dec.t_morph_ms = reported_morph;
    dec.chosen_cost_ms = reported_morph;
    dec.selected_bw_gbps = h2d_bw;
    dec.hop_tier = FabricTier::kSelf;
  }
  return dec;
}

bool ClusterRouter::PlanTransition(const TransitionRequest& req,
                                   RouteDecision* out) {
  if (!out || req.src_gpu < 0) return false;
  std::lock_guard<std::mutex> lock(mu_);
  if (static_cast<size_t>(req.src_gpu) >= workers_.size()) return false;

  std::vector<WorkerState> eval_w = workers_;
  if (!req.feasible_queue_wait_ms.empty()) {
    for (size_t g = 0; g < eval_w.size() && g < req.feasible_queue_wait_ms.size(); ++g) {
      if (req.feasible_queue_wait_ms[g] >= 0.0) {
        eval_w[g].queue_wait_ms = SafeNonNeg(req.feasible_queue_wait_ms[g]);
      }
    }
  }

  RouteDecision dec;
  if (config_.routing_mode == RoutingMode::kDualPath) {
    dec = DecideDualPathLocked(req, eval_w);
  } else if (config_.routing_mode == RoutingMode::kStaticFission ||
             config_.routing_mode == RoutingMode::kTwoStageShm) {
    const int dst = SelectStaticGenLocked(req, eval_w, req.gpu_busy);
    const double bw = EffectiveP2pWithContentionLocked(req.src_gpu, dst);
    const double t_ship =
        (static_cast<double>(req.EffectiveStateBytes()) / 1e9) /
            std::max(1e-6, bw) * 1000.0 +
        topology_.HandoffMs(req.src_gpu, dst);
    dec.path = RoutePath::kStateShip;
    dec.ship_mode = (config_.routing_mode == RoutingMode::kStaticFission)
                        ? ShipMode::kNcclStatic
                        : ShipMode::kShmStatic;
    dec.src_gpu = req.src_gpu;
    dec.dst_gpu = dst;
    dec.t_ship_ms = Round3(t_ship);
    dec.t_morph_ms = -1.0;
    dec.chosen_cost_ms = dec.t_ship_ms;
    dec.selected_bw_gbps = Round3(bw);
    dec.hop_tier = topology_.Tier(req.src_gpu, dst);
  } else {
    const double q_ms = Round3(SafeNonNeg(eval_w[static_cast<size_t>(req.src_gpu)].queue_wait_ms));
    dec.path = RoutePath::kInPlaceMorph;
    dec.ship_mode = ShipMode::kNone;
    dec.src_gpu = req.src_gpu;
    dec.dst_gpu = req.src_gpu;
    dec.t_ship_ms = -1.0;
    dec.t_morph_ms = q_ms;
    dec.chosen_cost_ms = q_ms;
    dec.selected_bw_gbps = topology_.SoloH2dGbps(req.src_gpu);
    dec.hop_tier = FabricTier::kSelf;
  }

  // Atomic H2D / KV / queue reservation on destination GPU.
  const size_t dst_idx = static_cast<size_t>(dec.dst_gpu);
  if (dst_idx < workers_.size()) {
    auto& dst_w = workers_[dst_idx];
    if (config_.routing_mode == RoutingMode::kDualPath && config_.use_h2d_pacer) {
      const double missing =
          (1.0 - SafeAlpha(dst_w.expert_alpha)) *
          static_cast<double>(std::max<int64_t>(0, req.gen_expert_bytes));
      if (missing > 0.0) {
        const int active = ProspectiveH2dConcurrencyLocked(dec.dst_gpu);
        const double h2d_bw = (dec.path == RoutePath::kStateShip)
                                  ? topology_.EffectiveH2dGbps(dec.dst_gpu, active)
                                  : dec.selected_bw_gbps;
        const double dma_ms = (missing / 1e9) / std::max(1e-6, h2d_bw) * 1000.0;
        h2d_timeline_.ReserveSlot(dec.dst_gpu, dma_ms,
                                  req.now_ms + SafeNonNeg(dst_w.queue_wait_ms));
      }
    }
    if (dec.ship_mode != ShipMode::kNone && dec.dst_gpu != req.src_gpu) {
      const int64_t res_kv = std::max<int64_t>(0, req.EffectiveStateBytes());
      inflight_kv_reserved_[dst_idx] += res_kv;
      dst_w.kv_free_bytes = std::max<int64_t>(0, dst_w.kv_free_bytes - res_kv);
      dec.reserved_kv_bytes = res_kv;
    }
    dst_w.queue_wait_ms += SafeNonNeg(req.est_dit_ms);
  }
  *out = dec;
  return true;
}

int ClusterRouter::SelectWorkSteal(
    int idle_gpu, double now_ms,
    const std::vector<WorkStealCandidate>& candidates) const {
  if (idle_gpu < 0 || candidates.empty()) return -1;
  std::lock_guard<std::mutex> lock(mu_);
  const size_t idle_idx = static_cast<size_t>(idle_gpu);
  if (idle_idx >= workers_.size()) return -1;
  const auto& idle_w = workers_[idle_idx];
  const int64_t idle_free = std::max<int64_t>(0, idle_w.kv_free_bytes);

  // Late-binding re-evaluation of Eq. (4): pick the waiting candidate maximizing
  // strict positive latency reduction `wait_ahead_ms - (t_ship + t_morph) > 0`.
  int best_idx = -1;
  double best_gain_ms = 0.0;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (c.src_gpu == idle_gpu) continue;
    if (c.wait_ahead_ms <= 0.0) continue;
    if (c.est_mem_bytes > 0 && c.est_mem_bytes > idle_free) continue;

    const int origin = (c.origin_gpu >= 0) ? c.origin_gpu : c.src_gpu;
    const int64_t state_b = std::max<int64_t>(0, c.state_bytes);
    if (state_b > idle_free) continue;

    double t_ship = 0.0;
    if (origin >= 0 && origin != idle_gpu && state_b > 0) {
      const FabricTier tier = topology_.Tier(origin, idle_gpu);
      if (tier == FabricTier::kInterSocket && !config_.allow_cross_half_ship) {
        continue;
      }
      if (tier == FabricTier::kInterNode && !config_.allow_inter_node_ship) {
        continue;
      }
      const double bw =
          std::max(1e-6, EffectiveP2pWithContentionLocked(origin, idle_gpu));
      const double handoff = config_.state_handoff_ms_override.value_or(
          topology_.HandoffMs(origin, idle_gpu));
      t_ship = (static_cast<double>(state_b) / (bw * 1e9)) * 1000.0 + handoff;
    }

    TransitionRequest probe_req;
    probe_req.src_gpu = idle_gpu;
    probe_req.arch = c.arch;
    probe_req.model_family = c.model_family;
    probe_req.gen_expert_bytes = c.gen_expert_bytes;
    probe_req.dit_step1_ms = c.dit_step1_ms;
    probe_req.num_layers = std::max(1, c.num_layers);
    probe_req.resolution = c.resolution;
    WorkerState probe_w = idle_w;
    probe_w.queue_wait_ms = 0.0;
    const double t_morph =
        (SafeAlpha(idle_w.expert_alpha) < 1.0)
            ? EvalPathBLocked(probe_req, probe_w, now_ms).first
            : 0.0;

    const double net_gain = c.wait_ahead_ms - (t_ship + t_morph);
    if (net_gain > best_gain_ms) {
      best_gain_ms = net_gain;
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

void ClusterRouter::ReserveQueue(int gpu_id, double delta_ms) {
  const double d = SafeNonNeg(delta_ms);
  if (gpu_id < 0 || d <= 0.0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (static_cast<size_t>(gpu_id) < workers_.size()) {
    workers_[static_cast<size_t>(gpu_id)].queue_wait_ms += d;
  }
}

void ClusterRouter::ReleaseQueue(int gpu_id, double delta_ms) {
  const double d = SafeNonNeg(delta_ms);
  if (gpu_id < 0 || d <= 0.0) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (static_cast<size_t>(gpu_id) < workers_.size()) {
    auto& q = workers_[static_cast<size_t>(gpu_id)].queue_wait_ms;
    q = std::max(0.0, q - d);
  }
}

void ClusterRouter::ReserveKv(int gpu_id, int64_t bytes) {
  const int64_t b = std::max<int64_t>(0, bytes);
  if (gpu_id < 0 || b <= 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  const size_t idx = static_cast<size_t>(gpu_id);
  if (idx >= workers_.size()) return;
  inflight_kv_reserved_[idx] += b;
  workers_[idx].kv_free_bytes = std::max<int64_t>(0, workers_[idx].kv_free_bytes - b);
}

void ClusterRouter::ReleaseKv(int gpu_id, int64_t bytes,
                              std::optional<int64_t> latest_kv_free_bytes,
                              std::optional<int64_t> telemetry_seq) {
  if (gpu_id < 0) return;
  const int64_t rel = std::max<int64_t>(0, bytes);
  std::lock_guard<std::mutex> lock(mu_);
  const size_t idx = static_cast<size_t>(gpu_id);
  if (idx >= workers_.size()) return;
  inflight_kv_reserved_[idx] = std::max<int64_t>(0, inflight_kv_reserved_[idx] - rel);
  bool accept = latest_kv_free_bytes.has_value();
  if (accept && telemetry_seq.has_value()) {
    if (*telemetry_seq < last_telemetry_seq_[idx]) {
      accept = false;
    } else {
      last_telemetry_seq_[idx] = *telemetry_seq;
    }
  }
  if (accept) raw_kv_free_bytes_[idx] = std::max<int64_t>(0, *latest_kv_free_bytes);
  workers_[idx].kv_free_bytes =
      std::max<int64_t>(0, raw_kv_free_bytes_[idx] - inflight_kv_reserved_[idx]);
}

void ClusterRouter::ReassignDitReservation(int old_gpu, int new_gpu,
                                           double est_dit_ms,
                                           int64_t kv_bytes_to_move,
                                           bool release_kv_on_new) {
  const double d = SafeNonNeg(est_dit_ms);
  const int64_t kv = std::max<int64_t>(0, kv_bytes_to_move);
  std::lock_guard<std::mutex> lock(mu_);
  const auto valid = [&](int g) {
    return g >= 0 && static_cast<size_t>(g) < workers_.size();
  };
  if (d > 0.0 && old_gpu != new_gpu) {
    if (valid(old_gpu)) {
      auto& q = workers_[static_cast<size_t>(old_gpu)].queue_wait_ms;
      q = std::max(0.0, q - d);
    }
    if (valid(new_gpu)) {
      workers_[static_cast<size_t>(new_gpu)].queue_wait_ms += d;
    }
  }
  if (kv > 0 && (old_gpu != new_gpu || release_kv_on_new)) {
    if (valid(old_gpu)) {
      const size_t oi = static_cast<size_t>(old_gpu);
      inflight_kv_reserved_[oi] = std::max<int64_t>(0, inflight_kv_reserved_[oi] - kv);
      workers_[oi].kv_free_bytes =
          std::max<int64_t>(0, raw_kv_free_bytes_[oi] - inflight_kv_reserved_[oi]);
    }
    if (!release_kv_on_new && valid(new_gpu)) {
      const size_t ni = static_cast<size_t>(new_gpu);
      inflight_kv_reserved_[ni] += kv;
      workers_[ni].kv_free_bytes =
          std::max<int64_t>(0, workers_[ni].kv_free_bytes - kv);
    }
  }
}

double ClusterRouter::AnalyticalCrossoverKvMib(double alpha,
                                               int64_t gen_expert_bytes,
                                               double dit_step1_ms,
                                               int src_gpu, int dst_gpu,
                                               int num_layers) const {
  std::lock_guard<std::mutex> lock(mu_);
  WorkerState w_src;
  w_src.gpu_id = src_gpu;
  w_src.expert_alpha = SafeAlpha(alpha);
  TransitionRequest req;
  req.src_gpu = src_gpu;
  req.gen_expert_bytes = std::max<int64_t>(0, gen_expert_bytes);
  req.dit_step1_ms = SafeNonNeg(dit_step1_ms);
  req.num_layers = std::max(1, num_layers);
  const double t_morph_ms = EvalPathBLocked(req, w_src, 0.0).first;
  const double handoff = config_.state_handoff_ms_override.value_or(
      topology_.HandoffMs(src_gpu, dst_gpu));
  const double kv_bytes = (std::max(0.0, t_morph_ms - handoff) / 1000.0) *
                          EffectiveP2pWithContentionLocked(src_gpu, dst_gpu) *
                          1e9;
  return std::round((kv_bytes / static_cast<double>(kMiB)) * 10.0) / 10.0;
}

}  // namespace crossfade::control
