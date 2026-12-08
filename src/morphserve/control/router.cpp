#include "morphserve/control/router.hpp"

#include "morphserve/control/hash_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace morphserve::control {

namespace {

inline int pos_mod(int x, int m) noexcept {
    if (m <= 1) return 0;
    const int r = x % m;
    return (r < 0) ? (r + m) : r;
}

inline double safe_nonneg(double v) noexcept {
    return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

inline double safe_alpha(double a) noexcept {
    return std::isfinite(a) ? std::clamp(a, 0.0, 1.0) : 0.0;
}

const WorkerState& worker_or_default(const std::map<int, WorkerState>& w_map, int g) noexcept {
    static const WorkerState kEmpty{};
    auto it = w_map.find(g);
    return (it != w_map.end()) ? it->second : kEmpty;
}

template <typename MapT, typename ValT>
ValT map_get(const MapT& m, int key, ValT def) {
    auto it = m.find(key);
    return (it != m.end()) ? it->second : def;
}

std::string infer_model_family(const CPTGRequestSpec& req) {
    return !req.model_family.empty()
               ? req.model_family
               : (req.architecture == "bridge_mllm_dit" ? "internvl_u" : "bagel");
}

double stretched_queue_wait_ms(
    const CPTGRequestSpec& req,
    const WorkerState& w,
    const std::string& cost_model_mode,
    const PerformanceAtlas& atlas) {
    const double q_wait = safe_nonneg(w.queue_wait_ms);
    const int eff_res = (w.active_dit_resolution > 0) ? w.active_dit_resolution : req.resolution;
    const double stretch =
        (cost_model_mode == "atlas_3d" && w.colocated_ar_b > 0)
            ? atlas.dit_step_stretch_factor(infer_model_family(req), eff_res, w.colocated_ar_b)
            : 1.0;
    const double one_dit_ms = safe_nonneg(req.dit_step1_ms) * static_cast<double>(std::max(1, req.dit_total_steps));
    const double rem_ms = safe_nonneg(w.active_dit_remaining_ms);
    const double active_dit_ms = (rem_ms > 0.0) ? std::min(q_wait, rem_ms) : std::min(q_wait, one_dit_ms);
    return q_wait + active_dit_ms * std::max(0.0, stretch - 1.0);
}

int tier_rank_for(const ClusterTopologyProfile& topo, int src_gpu, int dst_gpu) {
    const std::string t = topo.fabric_tier(src_gpu, dst_gpu);
    if (t == "intra_half") return 0;
    if (t == "inter_socket") return 1;
    if (t == "inter_node") return 2;
    return 3;
}

int select_static_gen_gpu_unlocked(
    const ClusterTopologyProfile& topo,
    const std::string& routing_mode,
    const std::vector<int>& static_gen_ranks,
    int src_und_gpu,
    const std::map<int, WorkerState>& w_map,
    const std::map<int, bool>& gpu_busy,
    int64_t required_kv_bytes) {
    if (static_gen_ranks.empty()) return src_und_gpu;
    const int64_t need_b = std::max<int64_t>(64LL * kMiB, required_kv_bytes);
    const double state_b = static_cast<double>(std::max<int64_t>(1LL * kMiB, required_kv_bytes));
    const bool is_shm = (routing_mode == "twostage_shm");

    std::vector<int> cands = static_gen_ranks;
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        auto key_of = [&](int g) {
            const auto& wg = worker_or_default(w_map, g);
            const double wg_q = safe_nonneg(wg.queue_wait_ms);
            const int same_n = topo.same_node(src_und_gpu, g) ? 0 : 1;
            const int kv_ok = wg.kv_free_bytes >= need_b ? 0 : 1;
            const bool busy = map_get(gpu_busy, g, false);
            const int tr = tier_rank_for(topo, src_und_gpu, g);
            if (is_shm) {
                return std::make_tuple(same_n, kv_ok, round_3(wg_q), busy ? 1 : 0, tr, g);
            }
            const double bw = std::max(0.5, safe_nonneg(topo.effective_p2p_gbps(src_und_gpu, g)));
            const double t_ship = (state_b / 1e9) / bw * 1000.0 + safe_nonneg(topo.handoff_ms(src_und_gpu, g));
            return std::make_tuple(same_n, kv_ok, round_3(t_ship + wg_q), tr, busy ? 1 : 0, g);
        };
        return key_of(a) < key_of(b);
    });
    return cands.front();
}

}  // namespace

int64_t CPTGRequestSpec::effective_state_bytes() const {
    if (architecture == "bridge_mllm_dit") return (bridge_bytes > 0) ? bridge_bytes : kv_bytes;
    if (architecture == "tight_mot") return kv_bytes;
    throw std::invalid_argument("unsupported CPTG architecture: " + architecture);
}

nlohmann::json CPTGRequestSpec::to_json() const {
    return {
        {"req_id", req_id},
        {"src_gpu", src_gpu},
        {"architecture", architecture},
        {"kv_bytes", kv_bytes},
        {"bridge_bytes", bridge_bytes},
        {"gen_expert_bytes", gen_expert_bytes},
        {"dit_step1_ms", dit_step1_ms},
        {"dit_total_steps", dit_total_steps},
        {"resolution", resolution},
        {"interleaved_roundtrip_gamma", interleaved_roundtrip_gamma},
        {"model_family", model_family},
        {"src_hold_credit_ms", src_hold_credit_ms},
        {"src_lock_held", src_lock_held},
    };
}

CPTGRequestSpec CPTGRequestSpec::from_json(const nlohmann::json& j) {
    CPTGRequestSpec r;
    r.req_id = j.value("req_id", "");
    r.src_gpu = j.value("src_gpu", 0);
    r.architecture = j.value("architecture", "tight_mot");
    r.kv_bytes = j.value("kv_bytes", int64_t{0});
    r.bridge_bytes = j.value("bridge_bytes", int64_t{0});
    r.gen_expert_bytes = j.value("gen_expert_bytes", default_operator_profile().bagel_expert_bytes);
    r.dit_step1_ms = j.value("dit_step1_ms", default_operator_profile().bagel_dit_512_step_ms);
    r.dit_total_steps = j.value("dit_total_steps", 20);
    r.resolution = j.value("resolution", 512);
    r.interleaved_roundtrip_gamma = j.value("interleaved_roundtrip_gamma", 1.0);
    r.model_family = j.value("model_family", "");
    r.src_hold_credit_ms = std::max(0.0, j.value("src_hold_credit_ms", 0.0));
    r.src_lock_held = j.value("src_lock_held", false);
    return r;
}

nlohmann::json WorkerState::to_json() const {
    return {
        {"gpu_id", gpu_id},
        {"role", role},
        {"expert_alpha", expert_alpha},
        {"queue_wait_ms", queue_wait_ms},
        {"active_h2d_transfers", active_h2d_transfers},
        {"kv_free_bytes", kv_free_bytes},
        {"p2p_concurrent_links", p2p_concurrent_links},
        {"post_evict", post_evict},
        {"colocated_ar_b", colocated_ar_b},
        {"active_dit_resolution", active_dit_resolution},
        {"active_dit_remaining_ms", active_dit_remaining_ms},
        {"soft_role", soft_role},
    };
}

WorkerState WorkerState::from_json(const nlohmann::json& j) {
    WorkerState w;
    w.gpu_id = j.value("gpu_id", 0);
    w.role = j.value("role", "hybrid");
    w.expert_alpha = j.value("expert_alpha", 1.0);
    w.queue_wait_ms = j.value("queue_wait_ms", 0.0);
    w.active_h2d_transfers = j.value("active_h2d_transfers", 0);
    w.kv_free_bytes = j.value("kv_free_bytes", 12LL * kGiB);
    w.p2p_concurrent_links = j.value("p2p_concurrent_links", 1);
    w.post_evict = j.value("post_evict", false);
    w.colocated_ar_b = j.value("colocated_ar_b", 0);
    w.active_dit_resolution = j.value("active_dit_resolution", 0);
    w.active_dit_remaining_ms = std::max(0.0, j.value("active_dit_remaining_ms", 0.0));
    w.soft_role = j.value("soft_role", std::string{});
    return w;
}

nlohmann::json RouteDecision::to_json() const {
    return {
        {"req_id", req_id},
        {"path", path},
        {"src_gpu", src_gpu},
        {"dst_gpu", dst_gpu},
        {"t_ship_ms", std::isinf(t_ship_ms) ? -1.0 : t_ship_ms},
        {"t_morph_ms", std::isinf(t_morph_ms) ? -1.0 : t_morph_ms},
        {"chosen_cost_ms", chosen_cost_ms},
        {"selected_bw_gbps", selected_bw_gbps},
        {"effective_state_mib", effective_state_mib},
        {"reason", reason},
        {"hop_tier", hop_tier},
    };
}

DualPathMorphRouter::DualPathMorphRouter(
    ClusterTopologyProfile topology,
    std::shared_ptr<runtime::HalfNodeH2DPacer> pacer,
    OperatorLatencyProfile operator_profile,
    std::optional<double> state_handoff_ms,
    double map_overhead_ms_full,
    double overlap_efficiency,
    bool allow_cross_half_state_ship,
    bool allow_inter_node_state_ship,
    int64_t max_inter_node_state_bytes,
    std::string cost_model_mode,
    PerformanceAtlas performance_atlas)
    : topology_(std::move(topology)),
      pacer_(pacer ? std::move(pacer)
                   : std::make_shared<runtime::HalfNodeH2DPacer>(topology_.gpu_to_group_map(), 1)),
      operator_profile_(operator_profile),
      state_handoff_ms_(state_handoff_ms),
      map_overhead_ms_full_(map_overhead_ms_full),
      overlap_efficiency_(overlap_efficiency),
      allow_cross_half_state_ship_(allow_cross_half_state_ship),
      allow_inter_node_state_ship_(allow_inter_node_state_ship),
      max_inter_node_state_bytes_(max_inter_node_state_bytes),
      cost_model_mode_(std::move(cost_model_mode)),
      atlas_(std::move(performance_atlas)) {}

std::string DualPathMorphRouter::cost_model_mode() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cost_model_mode_;
}

void DualPathMorphRouter::set_cost_model_mode(std::string mode) {
    std::lock_guard<std::mutex> lock(mu_);
    cost_model_mode_ = std::move(mode);
}

PerformanceAtlas DualPathMorphRouter::performance_atlas() const {
    std::lock_guard<std::mutex> lock(mu_);
    return atlas_;
}

void DualPathMorphRouter::set_performance_atlas(PerformanceAtlas atlas) {
    std::lock_guard<std::mutex> lock(mu_);
    atlas_ = std::move(atlas);
}

std::map<int, WorkerState> DualPathMorphRouter::init_workers(
    int num_gpus,
    const std::function<std::string(int)>& role_of,
    const std::map<int, double>& initial_alphas,
    const std::map<int, int64_t>& kv_free_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    raw_kv_free_bytes_.clear();
    inflight_kv_reserved_bytes_.clear();
    last_telemetry_seq_.clear();
    ext_ledgers_.clear();
    worker_states_.clear();
    for (int g = 0; g < num_gpus; ++g) {
        const int64_t raw_b = std::max<int64_t>(0, map_get(kv_free_bytes, g, 16LL * kGiB));
        raw_kv_free_bytes_[g] = raw_b;
        inflight_kv_reserved_bytes_[g] = 0;
        last_telemetry_seq_[g] = -1;
        WorkerState ws;
        ws.gpu_id = g;
        ws.role = role_of ? role_of(g) : "hybrid";
        ws.expert_alpha = map_get(initial_alphas, g, 1.0);
        ws.kv_free_bytes = raw_b;
        worker_states_[g] = std::move(ws);
    }
    rr_cursor_ = 0;
    return worker_states_;
}

std::map<int, WorkerState> DualPathMorphRouter::worker_states_snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    return worker_states_;
}

WorkerState DualPathMorphRouter::get_worker_state(int gpu_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = worker_states_.find(gpu_id);
    if (it == worker_states_.end()) {
        throw std::out_of_range("worker state not found for gpu_id=" + std::to_string(gpu_id));
    }
    return it->second;
}

void DualPathMorphRouter::set_worker_state_fields(
    int gpu_id,
    std::optional<double> expert_alpha,
    std::optional<double> queue_wait_ms,
    std::optional<int> active_h2d_transfers,
    std::optional<int64_t> kv_free_bytes,
    std::optional<int> p2p_concurrent_links) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& w = worker_states_[gpu_id];
    w.gpu_id = gpu_id;
    if (expert_alpha.has_value()) w.expert_alpha = *expert_alpha;
    if (queue_wait_ms.has_value()) w.queue_wait_ms = std::max(0.0, *queue_wait_ms);
    if (active_h2d_transfers.has_value()) w.active_h2d_transfers = std::max(0, *active_h2d_transfers);
    if (kv_free_bytes.has_value()) {
        const int64_t v = std::max<int64_t>(0, *kv_free_bytes);
        w.kv_free_bytes = v;
        raw_kv_free_bytes_[gpu_id] = v + inflight_kv_reserved_bytes_[gpu_id];
    }
    if (p2p_concurrent_links.has_value()) w.p2p_concurrent_links = std::max(1, *p2p_concurrent_links);
}

void DualPathMorphRouter::update_worker_telemetry(
    int gpu_id,
    std::optional<double> expert_alpha,
    std::optional<int64_t> kv_free_bytes,
    std::optional<int64_t> telemetry_seq,
    std::map<int, WorkerState>* ext_workers) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;
    auto it = w_map.find(gpu_id);
    if (it == w_map.end()) return;
    auto& raw_map = ext_workers ? ext_ledgers_[ext_workers].raw_kv_free_bytes : raw_kv_free_bytes_;
    auto& inf_map = ext_workers ? ext_ledgers_[ext_workers].inflight_kv_reserved_bytes : inflight_kv_reserved_bytes_;
    auto& seq_map = ext_workers ? ext_ledgers_[ext_workers].last_telemetry_seq : last_telemetry_seq_;
    if (telemetry_seq.has_value()) {
        if (*telemetry_seq < map_get(seq_map, gpu_id, int64_t{-1})) return;
        seq_map[gpu_id] = *telemetry_seq;
    }
    if (expert_alpha.has_value() && std::isfinite(*expert_alpha)) {
        const double new_a = *expert_alpha;
        if (new_a < it->second.expert_alpha - 1e-4) it->second.post_evict = true;
        else if (new_a >= 0.999) it->second.post_evict = false;
        it->second.expert_alpha = new_a;
    }
    if (kv_free_bytes.has_value()) {
        const int64_t raw_b = std::max<int64_t>(0, *kv_free_bytes);
        raw_map[gpu_id] = raw_b;
        it->second.kv_free_bytes = std::max<int64_t>(0, raw_b - map_get(inf_map, gpu_id, int64_t{0}));
    }
}

void DualPathMorphRouter::reserve_ar_queue(int gpu_id, double est_ar_ms) {
    const double delta = std::max(0.0, est_ar_ms);
    if (delta <= 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = worker_states_.find(gpu_id); it != worker_states_.end()) it->second.queue_wait_ms += delta;
}

void DualPathMorphRouter::release_ar_queue(int gpu_id, double est_ar_ms) {
    const double delta = std::max(0.0, est_ar_ms);
    if (delta <= 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = worker_states_.find(gpu_id); it != worker_states_.end()) {
        it->second.queue_wait_ms = std::max(0.0, it->second.queue_wait_ms - delta);
    }
}

void DualPathMorphRouter::set_colocated_ar_count(int gpu_id, int count) {
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = worker_states_.find(gpu_id); it != worker_states_.end()) {
        it->second.colocated_ar_b = std::max(0, count);
    }
}

void DualPathMorphRouter::set_active_dit(int gpu_id, int resolution, double remaining_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = worker_states_.find(gpu_id); it != worker_states_.end()) {
        it->second.active_dit_resolution = std::max(0, resolution);
        it->second.active_dit_remaining_ms = std::max(0.0, remaining_ms);
    }
}

void DualPathMorphRouter::set_soft_roles(const std::map<int, std::string>& roles) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& [gid, role] : roles) {
        if (auto it = worker_states_.find(gid); it != worker_states_.end()) {
            if (role == "vlm" || role == "dec" || role.empty()) {
                it->second.soft_role = role;
            }
        }
    }
}

int DualPathMorphRouter::select_initial_gpu(
    int num_gpus,
    const std::string& routing_mode,
    const std::string& preemption_mode,
    const std::vector<int>& static_und_ranks,
    const std::string& modality_plan,
    const std::map<int, WorkerState>* ext_workers,
    const std::map<int, bool>& gpu_busy,
    const std::map<int, int>& active_dit_ranks,
    const std::map<int, int>& active_preemptions,
    int max_preemptions_per_gpu,
    const std::string& architecture,
    const std::map<int, double>& feasible_queue_wait_ms,
    const std::map<int, int>& active_dit_slo_critical,
    const std::map<int, int>& active_dit_height) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto& w_map = ext_workers ? *ext_workers : worker_states_;
    const int n = std::max(1, num_gpus);
    const int64_t min_kv_b = 128LL * kMiB;
    const int cur = rr_cursor_;

    auto finish = [&](int chosen) -> int {
        rr_cursor_ = (chosen + 1) % n;
        return chosen;
    };
    auto is_busy = [&](int g) { return map_get(gpu_busy, g, false); };
    auto dit_cnt = [&](int g) { return map_get(active_dit_ranks, g, 0); };
    auto pre_cnt = [&](int g) { return map_get(active_preemptions, g, 0); };
    auto dit_crit = [&](int g) { return std::clamp(map_get(active_dit_slo_critical, g, 0), 0, 2); };
    auto dit_preempt_tier = [&](int g) {
        if (dit_cnt(g) <= 0) return 0;
        return (map_get(active_dit_height, g, 0) >= 1024) ? 2 : 1;
    };
    auto eff_queue_ms = [&](int g) {
        const double raw_q = safe_nonneg(worker_or_default(w_map, g).queue_wait_ms);
        if (auto fit = feasible_queue_wait_ms.find(g); fit != feasible_queue_wait_ms.end()) {
            return safe_nonneg(fit->second) + 0.02 * raw_q;
        }
        return raw_q;
    };
    auto ar_alpha_tier = [&](int g) {
        const auto& wg = worker_or_default(w_map, g);
        const double alpha = safe_alpha(wg.expert_alpha);
        if (architecture == "bridge_mllm_dit") {
            if (routing_mode == "dual_path" && !wg.soft_role.empty()) {
                if (wg.soft_role == "vlm") return 0;
                if (wg.soft_role == "dec") return 2;
            }
            return alpha <= 0.01 ? 0 : 1;
        }
        return alpha <= 0.50 ? 0 : 1;
    };
    auto dit_alpha_tier = [&](int g) { return (safe_alpha(worker_or_default(w_map, g).expert_alpha) > 0.50) ? 0 : 1; };

    if ((routing_mode == "twostage_shm" || routing_mode == "static_nccl_fission") && !static_und_ranks.empty()) {
        std::vector<int> cands = static_und_ranks;
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            auto key = [&](int g) {
                const auto& w = worker_or_default(w_map, g);
                return std::make_tuple(w.kv_free_bytes >= min_kv_b ? 0 : 1, safe_nonneg(w.queue_wait_ms), is_busy(g), pos_mod(g - cur, n));
            };
            return key(a) < key(b);
        });
        return finish(cands.front());
    }

    if (modality_plan == "ar_only" || modality_plan == "cot_then_dit") {
        const bool is_ar_only = (modality_plan == "ar_only");
        std::vector<int> idle;
        for (int g = 0; g < n; ++g) {
            const auto& wg = worker_or_default(w_map, g);
            if (!is_busy(g) && safe_nonneg(wg.queue_wait_ms) <= 1.0 && wg.kv_free_bytes >= min_kv_b) idle.push_back(g);
        }
        if (!idle.empty()) {
            const bool prefer_high_alpha = (!is_ar_only && routing_mode == "dual_path" && architecture != "bridge_mllm_dit");
            std::sort(idle.begin(), idle.end(), [&](int a, int b) {
                auto key = [&](int g) {
                    const double prio = is_ar_only ? static_cast<double>(ar_alpha_tier(g))
                                                   : (prefer_high_alpha ? static_cast<double>(dit_alpha_tier(g))
                                                                        : safe_alpha(worker_or_default(w_map, g).expert_alpha));
                    return std::make_tuple(prio, pos_mod(g - cur, n));
                };
                return key(a) < key(b);
            });
            return finish(idle.front());
        }
        if (preemption_mode != "non_preemptive") {
            const bool is_dual = (routing_mode == "dual_path");
            std::vector<int> elig;
            for (int g = 0; g < n; ++g) {
                if (pre_cnt(g) < max_preemptions_per_gpu && worker_or_default(w_map, g).kv_free_bytes >= min_kv_b) elig.push_back(g);
            }
            if (!elig.empty()) {
                auto eff_ar_load = [&](int g) {
                    const double q_clamped = std::min(1e9, safe_nonneg(worker_or_default(w_map, g).queue_wait_ms));
                    const int q_depth = (dit_cnt(g) == 0)
                                            ? static_cast<int>(std::floor(q_clamped / 1800.0))
                                            : 0;
                    return pre_cnt(g) + q_depth;
                };
                std::sort(elig.begin(), elig.end(), [&](int a, int b) {
                    auto key = [&](int g) {
                        const int ld = eff_ar_load(g);
                        const int dc = is_dual ? dit_crit(g) : 0;
                        const int crit = (dc >= 2) ? 2 : ((dc == 1 || ld >= 2) ? 1 : 0);
                        const int p_tier = is_dual ? dit_preempt_tier(g) : (dit_cnt(g) > 0 ? 1 : 0);
                        const double q_tie = is_ar_only
                                                 ? ((dit_cnt(g) == 0) ? round_3(safe_nonneg(worker_or_default(w_map, g).queue_wait_ms)) : 0.0)
                                                 : eff_queue_ms(g);
                        return std::make_tuple(
                            crit,
                            ld,
                            p_tier,
                            dc,
                            (is_dual && is_ar_only) ? ar_alpha_tier(g) : 0,
                            q_tie,
                            pos_mod(g - cur, n));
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
            const auto& w = worker_or_default(w_map, g);
            double alpha_key = 0.0;
            double eff_q = eff_queue_ms(g);
            if (routing_mode == "dual_path") {
                if (architecture == "bridge_mllm_dit") {
                    alpha_key = safe_alpha(w.expert_alpha);
                    if (w.soft_role == "dec") eff_q += 4500.0;
                    else if (w.soft_role.empty() && alpha_key > 0.01) eff_q += 1200.0;
                } else {
                    alpha_key = static_cast<double>(dit_alpha_tier(g));
                }
            }
            return std::make_tuple(w.kv_free_bytes >= min_kv_b ? 0 : 1, eff_q, is_busy(g), alpha_key, pos_mod(g - cur, n));
        };
        return key(a) < key(b);
    });
    return finish(cands.front());
}

int DualPathMorphRouter::select_static_gen_gpu(
    const std::string& routing_mode,
    const std::vector<int>& /*static_und_ranks*/,
    const std::vector<int>& static_gen_ranks,
    int src_und_gpu,
    const std::map<int, WorkerState>* ext_workers,
    const std::map<int, bool>& gpu_busy,
    int64_t required_kv_bytes) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto& w_map = ext_workers ? *ext_workers : worker_states_;
    return select_static_gen_gpu_unlocked(
        topology_, routing_mode, static_gen_ranks, src_und_gpu, w_map, gpu_busy, required_kv_bytes);
}

int DualPathMorphRouter::select_oom_retry_gpu(
    int failed_gpu,
    int num_gpus,
    const std::string& routing_mode,
    const std::vector<int>& static_und_ranks,
    const std::map<int, WorkerState>* ext_workers,
    const std::map<int, bool>& gpu_busy) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto& w_map = ext_workers ? *ext_workers : worker_states_;
    std::vector<int> cands;
    if ((routing_mode == "twostage_shm" || routing_mode == "static_nccl_fission") && !static_und_ranks.empty()) {
        for (int g : static_und_ranks) if (g != failed_gpu) cands.push_back(g);
        if (cands.empty()) return static_und_ranks.front();
    } else {
        for (int g = 0; g < num_gpus; ++g) if (g != failed_gpu) cands.push_back(g);
        if (cands.empty()) return failed_gpu;
    }
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        auto key = [&](int g) {
            const auto& w = worker_or_default(w_map, g);
            return std::make_tuple(
                w.kv_free_bytes >= 128LL * kMiB ? 0 : 1, safe_nonneg(w.queue_wait_ms), map_get(gpu_busy, g, false), g);
        };
        return key(a) < key(b);
    });
    return cands.front();
}

std::pair<double, double> DualPathMorphRouter::evaluate_path_b_morph_ms_with_model(
    const CPTGRequestSpec& req,
    const WorkerState& src_worker,
    double now_ms,
    const std::string& mode,
    const PerformanceAtlas& atlas) const {
    const std::string eff_fam = infer_model_family(req);
    const double eff_q_wait_ms = stretched_queue_wait_ms(req, src_worker, mode, atlas);
    const double eff_local_q_ms = std::max(0.0, eff_q_wait_ms - safe_nonneg(req.src_hold_credit_ms));
    const double soft_vlm_pen_ms =
        (req.architecture == "bridge_mllm_dit" && src_worker.soft_role == "vlm") ? 3500.0 : 0.0;
    const double alpha = safe_alpha(src_worker.expert_alpha);
    if ((1.0 - alpha) * static_cast<double>(std::max<int64_t>(0, req.gen_expert_bytes)) <= 0.0) {
        return {round_3(eff_local_q_ms + soft_vlm_pen_ms), topology_.solo_h2d_gbps(src_worker.gpu_id)};
    }

    const double h2d_wait_ms = pacer_ ? pacer_->predicted_wait_ms(src_worker.gpu_id, now_ms) : 0.0;
    const int active = (!pacer_ || pacer_->max_concurrent_per_half() == 1)
                           ? 1
                           : std::max(1, src_worker.active_h2d_transfers + 1);
    const double bw_h2d_gbps = topology_.effective_h2d_gbps(src_worker.gpu_id, active);
    const int num_layers = (eff_fam == "internvl_u") ? 20 : atlas.ref_num_layers();
    const bool eff_post_evict = src_worker.post_evict;

    MorphStallEstimate stall_est{};
    if (mode == "legacy_analytical") {
        stall_est = PerformanceAtlas::estimate_legacy_analytical(
            alpha, req.gen_expert_bytes, bw_h2d_gbps, req.dit_step1_ms, map_overhead_ms_full_, overlap_efficiency_);
    } else if (mode == "pipeline_analytical") {
        stall_est = PerformanceAtlas::estimate_pipeline_analytical(
            alpha, eff_post_evict, req.gen_expert_bytes, bw_h2d_gbps, req.dit_step1_ms,
            map_overhead_ms_full_, overlap_efficiency_, num_layers);
    } else {
        stall_est = atlas.estimate_morph_stall(
            eff_fam, req.resolution, alpha, eff_post_evict, req.gen_expert_bytes, bw_h2d_gbps,
            req.dit_step1_ms, map_overhead_ms_full_, overlap_efficiency_, num_layers);
    }
    return {round_3(eff_local_q_ms + h2d_wait_ms + stall_est.map_ms + stall_est.exposed_stall_ms + soft_vlm_pen_ms),
            round_3(bw_h2d_gbps)};
}

std::pair<double, double> DualPathMorphRouter::evaluate_path_a_ship_ms_with_model(
    const CPTGRequestSpec& req,
    const WorkerState& src_worker,
    const WorkerState& dst_worker,
    double now_ms,
    const std::string& mode,
    const PerformanceAtlas& atlas) const {
    const double state_bytes = static_cast<double>(std::max<int64_t>(0, req.effective_state_bytes()));
    const double inf = std::numeric_limits<double>::infinity();
    if (dst_worker.gpu_id == src_worker.gpu_id) return {inf, 0.0};
    // +512 MiB busy-destination guard prevents racing a busy peer's KV/VAE spike headroom.
    const double busy_dst_headroom_bytes =
        (req.architecture == "tight_mot" && safe_nonneg(dst_worker.queue_wait_ms) > 1.0 &&
         state_bytes > static_cast<double>(64LL * kMiB))
            ? static_cast<double>(512LL * kMiB)
            : 0.0;
    if (static_cast<double>(dst_worker.kv_free_bytes) < state_bytes + busy_dst_headroom_bytes) return {inf, 0.0};

    const std::string tier = topology_.fabric_tier(src_worker.gpu_id, dst_worker.gpu_id);
    if (tier == "inter_socket" && !allow_cross_half_state_ship_) return {inf, 0.0};
    if (tier == "inter_node" &&
        (!allow_inter_node_state_ship_ || state_bytes > static_cast<double>(max_inter_node_state_bytes_))) {
        return {inf, 0.0};
    }

    const int conc = std::max(1, std::min(src_worker.p2p_concurrent_links, dst_worker.p2p_concurrent_links));
    const double bw_p2p = topology_.effective_p2p_gbps(
        src_worker.gpu_id,
        dst_worker.gpu_id,
        (tier == "intra_half") ? conc : 1,
        (tier == "inter_socket") ? conc : 1,
        (tier == "inter_node") ? conc : 1);
    const double handoff = state_handoff_ms_.value_or(topology_.handoff_ms(src_worker.gpu_id, dst_worker.gpu_id));
    // Apply round-trip gamma = 1 + p_edit ONLY when destination requires return-shipping
    // (asymmetric/non-unified dedicated gen peer); unified dual_path peers run follow-up AR locally.
    const bool dst_needs_return_ship = (dst_worker.role == "gen" && req.architecture == "tight_mot");
    const double eff_gamma = dst_needs_return_ship ? std::max(1.0, safe_nonneg(req.interleaved_roundtrip_gamma)) : 1.0;
    const double ship_xfer_ms =
        (eff_gamma * state_bytes / 1e9) / bw_p2p * 1000.0 + handoff;
    const double eff_dst_q_ms = stretched_queue_wait_ms(req, dst_worker, mode, atlas);

    double dst_morph_ms = 0.0;
    if (safe_alpha(dst_worker.expert_alpha) < 1.0) {
        WorkerState probe = dst_worker;
        probe.queue_wait_ms = 0.0;
        dst_morph_ms = evaluate_path_b_morph_ms_with_model(req, probe, now_ms, mode, atlas).first;
    } else if (req.architecture == "bridge_mllm_dit" && dst_worker.soft_role == "vlm") {
        dst_morph_ms = 3500.0;
    }
    return {round_3(ship_xfer_ms + eff_dst_q_ms + dst_morph_ms), round_3(bw_p2p)};
}

RouteDecision DualPathMorphRouter::decide_with_model(
    const CPTGRequestSpec& req,
    const std::map<int, WorkerState>& w_map,
    double now_ms,
    const std::string& mode,
    const PerformanceAtlas& atlas) const {
    auto src_it = w_map.find(req.src_gpu);
    if (src_it == w_map.end()) {
        throw std::out_of_range("DualPathMorphRouter::decide: src_gpu=" + std::to_string(req.src_gpu) + " not found");
    }
    const auto& src_w = src_it->second;
    const auto [t_morph_ms, h2d_bw] = evaluate_path_b_morph_ms_with_model(req, src_w, now_ms, mode, atlas);

    double t_morph_zero_wait_ms = t_morph_ms;
    if (req.src_lock_held) {
        WorkerState src_zero = src_w;
        src_zero.queue_wait_ms = 0.0;
        t_morph_zero_wait_ms = evaluate_path_b_morph_ms_with_model(req, src_zero, now_ms, mode, atlas).first;
    }

    int best_dst = req.src_gpu;
    double best_ship_ms = std::numeric_limits<double>::infinity();
    double best_p2p_bw = 0.0;
    bool best_ship_wins = false;
    double best_any_ship_ms = std::numeric_limits<double>::infinity();

    for (int cand_id : topology_.peer_candidates(req.src_gpu, true)) {
        auto it = w_map.find(cand_id);
        if (it == w_map.end()) continue;
        const auto [t_ship, bw_p2p] = evaluate_path_a_ship_ms_with_model(req, src_w, it->second, now_ms, mode, atlas);
        if (t_ship < best_any_ship_ms) best_any_ship_ms = t_ship;

        const bool peer_idle = (safe_nonneg(it->second.queue_wait_ms) <= 1.0);
        const bool src_has_backlog = (safe_nonneg(src_w.queue_wait_ms) > 500.0);
        const double local_threshold_ms =
            (req.src_lock_held && !(peer_idle && src_has_backlog)) ? t_morph_zero_wait_ms : t_morph_ms;
        const bool hot_busy_large_kv =
            (req.architecture == "tight_mot") && (safe_alpha(src_w.expert_alpha) >= 0.99) &&
            (!peer_idle) && (req.effective_state_bytes() > 64LL * kMiB);
        const double hysteresis_ms = hot_busy_large_kv ? 2000.0 : 0.0;
        if (t_ship + hysteresis_ms < local_threshold_ms && t_ship < best_ship_ms) {
            best_ship_ms = t_ship;
            best_dst = cand_id;
            best_p2p_bw = bw_p2p;
            best_ship_wins = true;
        }
    }

    const double state_mib = round_2(static_cast<double>(req.effective_state_bytes()) / static_cast<double>(kMiB));
    const double reported_morph_ms = req.src_lock_held ? t_morph_zero_wait_ms : t_morph_ms;
    char reason_buf[256];
    if (best_ship_wins) {
        const std::string tier = topology_.fabric_tier(req.src_gpu, best_dst);
        const std::string hop_label = (tier == "intra_half") ? "same_half" : tier;
        std::snprintf(
            reason_buf,
            sizeof(reason_buf),
            "%s: %s state_ship(%.2fMiB) %.1fms < morph %.1fms",
            req.architecture.c_str(),
            hop_label.c_str(),
            state_mib,
            best_ship_ms,
            reported_morph_ms);
        return RouteDecision{
            req.req_id, "state_ship", req.src_gpu, best_dst, best_ship_ms, reported_morph_ms,
            best_ship_ms, best_p2p_bw, state_mib, reason_buf, tier};
    }

    std::snprintf(
        reason_buf,
        sizeof(reason_buf),
        "%s: in_place_morph(alpha=%.2f) %.1fms <= ship %.1fms",
        req.architecture.c_str(),
        src_w.expert_alpha,
        reported_morph_ms,
        best_any_ship_ms);
    return RouteDecision{
        req.req_id, "in_place_morph", req.src_gpu, req.src_gpu,
        (best_any_ship_ms < 1e12) ? best_any_ship_ms : -1.0,
        reported_morph_ms, reported_morph_ms, h2d_bw, state_mib, reason_buf, "in_place"};
}

std::pair<RouteDecision, std::string> DualPathMorphRouter::plan_transition_with_model(
    const std::string& routing_mode,
    const std::vector<int>& static_gen_ranks,
    const CPTGRequestSpec& req,
    const std::map<int, WorkerState>& w_map,
    const std::map<int, bool>& gpu_busy,
    double now_ms,
    const std::string& mode,
    const PerformanceAtlas& atlas) const {
    if (routing_mode == "dual_path") {
        RouteDecision dec = decide_with_model(req, w_map, now_ms, mode, atlas);
        const std::string ship_mode =
            (dec.path == "state_ship" && dec.dst_gpu != req.src_gpu) ? "nccl_dual" : "none";
        return {std::move(dec), ship_mode};
    }

    if (routing_mode == "static_nccl_fission" || routing_mode == "twostage_shm") {
        const int dst_gpu = select_static_gen_gpu_unlocked(
            topology_, routing_mode, static_gen_ranks, req.src_gpu, w_map, gpu_busy, req.effective_state_bytes());
        const std::string ship_mode = (routing_mode == "static_nccl_fission") ? "nccl_static" : "shm_static";
        const double bw = topology_.effective_p2p_gbps(req.src_gpu, dst_gpu);
        const double t_ship =
            (static_cast<double>(req.effective_state_bytes()) / 1e9) / std::max(0.5, bw) * 1000.0 +
            topology_.handoff_ms(req.src_gpu, dst_gpu);
        RouteDecision dec{
            req.req_id, "state_ship", req.src_gpu, dst_gpu, round_3(t_ship),
            std::numeric_limits<double>::infinity(), round_3(t_ship), round_3(bw),
            round_2(static_cast<double>(req.effective_state_bytes()) / static_cast<double>(kMiB)),
            "static " + routing_mode + " " + std::to_string(req.src_gpu) + "->" + std::to_string(dst_gpu),
            topology_.fabric_tier(req.src_gpu, dst_gpu)};
        return {std::move(dec), ship_mode};
    }

    const int dst_gpu = req.src_gpu;
    const double q_ms = round_3(safe_nonneg(worker_or_default(w_map, dst_gpu).queue_wait_ms));
    RouteDecision dec{
        req.req_id, "in_place_morph", req.src_gpu, dst_gpu, -1.0, q_ms, q_ms,
        topology_.solo_h2d_gbps(dst_gpu),
        round_2(static_cast<double>(req.effective_state_bytes()) / static_cast<double>(kMiB)),
        "sticky " + routing_mode + " on gpu " + std::to_string(dst_gpu), "in_place"};
    return {std::move(dec), "none"};
}

std::pair<double, double> DualPathMorphRouter::evaluate_path_b_morph_ms(
    const CPTGRequestSpec& req,
    const WorkerState& src_worker,
    double now_ms) const {
    std::lock_guard<std::mutex> lock(mu_);
    return evaluate_path_b_morph_ms_with_model(req, src_worker, now_ms, cost_model_mode_, atlas_);
}

std::pair<double, double> DualPathMorphRouter::evaluate_path_a_ship_ms(
    const CPTGRequestSpec& req,
    const WorkerState& src_worker,
    const WorkerState& dst_worker,
    double now_ms) const {
    std::lock_guard<std::mutex> lock(mu_);
    return evaluate_path_a_ship_ms_with_model(req, src_worker, dst_worker, now_ms, cost_model_mode_, atlas_);
}

RouteDecision DualPathMorphRouter::decide(
    const CPTGRequestSpec& req,
    const std::map<int, WorkerState>* ext_workers,
    double now_ms) const {
    std::lock_guard<std::mutex> lock(mu_);
    return decide_with_model(req, ext_workers ? *ext_workers : worker_states_, now_ms, cost_model_mode_, atlas_);
}

std::pair<RouteDecision, std::string> DualPathMorphRouter::plan_and_reserve_transition(
    const std::string& routing_mode,
    const std::vector<int>& /*static_und_ranks*/,
    const std::vector<int>& static_gen_ranks,
    const CPTGRequestSpec& req,
    double est_dit_ms,
    std::map<int, WorkerState>* ext_workers,
    const std::map<int, bool>& gpu_busy,
    bool use_pacer,
    double now_ms,
    const std::map<int, double>& feasible_queue_wait_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;

    const std::map<int, WorkerState>* eval_ptr = &w_map;
    std::map<int, WorkerState> eval_map;
    if (!feasible_queue_wait_ms.empty()) {
        eval_map = w_map;
        for (auto& [gid, ws] : eval_map) {
            if (auto fit = feasible_queue_wait_ms.find(gid); fit != feasible_queue_wait_ms.end()) {
                ws.queue_wait_ms = safe_nonneg(fit->second) + 0.02 * safe_nonneg(ws.queue_wait_ms);
            }
        }
        eval_ptr = &eval_map;
    }

    auto [dec, ship_mode] = plan_transition_with_model(
        routing_mode, static_gen_ranks, req, *eval_ptr, gpu_busy, now_ms, cost_model_mode_, atlas_);
    const int dst_gpu = dec.dst_gpu;

    auto dst_it = w_map.find(dst_gpu);
    if (routing_mode == "dual_path" && (dec.path == "in_place_morph" || dec.path == "state_ship") &&
        use_pacer && pacer_ && dst_it != w_map.end()) {
        const auto& dst_w = dst_it->second;
        const double missing = (1.0 - safe_alpha(dst_w.expert_alpha)) * static_cast<double>(std::max<int64_t>(0, req.gen_expert_bytes));
        if (missing > 0.0) {
            double h2d_bw = dec.selected_bw_gbps;
            if (dec.path == "state_ship") {
                const int active = (pacer_->max_concurrent_per_half() == 1)
                                       ? 1
                                       : std::max(1, dst_w.active_h2d_transfers + 1);
                h2d_bw = topology_.effective_h2d_gbps(dst_gpu, active);
            }
            const double dma_ms = (missing / 1e9) / std::max(1.0, h2d_bw) * 1000.0;
            pacer_->reserve_slot(dst_gpu, dma_ms, now_ms + safe_nonneg(dst_w.queue_wait_ms));
        }
    }
    if (dst_it != w_map.end()) {
        if (ship_mode != "none" && dst_gpu != req.src_gpu) {
            const int64_t res_kv = std::max<int64_t>(0, req.effective_state_bytes());
            if (ext_workers == nullptr) {
                if (!raw_kv_free_bytes_.count(dst_gpu)) {
                    raw_kv_free_bytes_[dst_gpu] = std::max<int64_t>(0, dst_it->second.kv_free_bytes);
                }
                inflight_kv_reserved_bytes_[dst_gpu] += res_kv;
            }
            dst_it->second.kv_free_bytes = std::max<int64_t>(0, dst_it->second.kv_free_bytes - res_kv);
        }
        dst_it->second.queue_wait_ms += safe_nonneg(est_dit_ms);
    }
    return {dec, ship_mode};
}

void DualPathMorphRouter::reserve_kv_bytes(
    int gpu_id,
    int64_t reserved_kv_bytes,
    std::map<int, WorkerState>* ext_workers) {
    const int64_t res_kv = std::max<int64_t>(0, reserved_kv_bytes);
    if (res_kv <= 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;
    auto it = w_map.find(gpu_id);
    if (it == w_map.end()) return;
    auto& raw_map = ext_workers ? ext_ledgers_[ext_workers].raw_kv_free_bytes : raw_kv_free_bytes_;
    auto& inf_map = ext_workers ? ext_ledgers_[ext_workers].inflight_kv_reserved_bytes : inflight_kv_reserved_bytes_;
    if (!raw_map.count(gpu_id)) raw_map[gpu_id] = std::max<int64_t>(0, it->second.kv_free_bytes);
    inf_map[gpu_id] += res_kv;
    it->second.kv_free_bytes = std::max<int64_t>(0, it->second.kv_free_bytes - res_kv);
}

void DualPathMorphRouter::release_kv_reservation(
    int gpu_id,
    int64_t reserved_kv_bytes,
    std::optional<int64_t> latest_kv_free_bytes,
    std::optional<int64_t> telemetry_seq,
    std::map<int, WorkerState>* ext_workers) {
    const int64_t rel = std::max<int64_t>(0, reserved_kv_bytes);
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;
    auto it = w_map.find(gpu_id);
    if (it == w_map.end()) return;

    auto& raw_map = ext_workers ? ext_ledgers_[ext_workers].raw_kv_free_bytes : raw_kv_free_bytes_;
    auto& inf_map = ext_workers ? ext_ledgers_[ext_workers].inflight_kv_reserved_bytes : inflight_kv_reserved_bytes_;
    auto& seq_map = ext_workers ? ext_ledgers_[ext_workers].last_telemetry_seq : last_telemetry_seq_;

    const int64_t cur_inf = std::max<int64_t>(0, inf_map[gpu_id] - rel);
    inf_map[gpu_id] = cur_inf;
    bool accept_latest = latest_kv_free_bytes.has_value();
    if (accept_latest && telemetry_seq.has_value()) {
        if (*telemetry_seq < map_get(seq_map, gpu_id, int64_t{-1})) accept_latest = false;
        else seq_map[gpu_id] = *telemetry_seq;
    }
    if (accept_latest) raw_map[gpu_id] = std::max<int64_t>(0, *latest_kv_free_bytes);
    const int64_t raw_b = raw_map.count(gpu_id) ? raw_map[gpu_id] : (it->second.kv_free_bytes + rel);
    it->second.kv_free_bytes = std::max<int64_t>(0, raw_b - cur_inf);
}

void DualPathMorphRouter::reserve_dit_queue(
    int gpu_id,
    double est_dit_ms,
    std::map<int, WorkerState>* ext_workers) {
    const double delta = safe_nonneg(est_dit_ms);
    if (delta <= 0.0) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;
    if (auto it = w_map.find(gpu_id); it != w_map.end()) {
        it->second.queue_wait_ms += delta;
    }
}

void DualPathMorphRouter::release_dit_reservation(
    int gpu_id,
    double est_dit_ms,
    std::map<int, WorkerState>* ext_workers) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;
    if (auto it = w_map.find(gpu_id); it != w_map.end()) {
        it->second.queue_wait_ms = std::max(0.0, it->second.queue_wait_ms - safe_nonneg(est_dit_ms));
    }
}

void DualPathMorphRouter::reassign_dit_reservation(
    int old_gpu,
    int new_gpu,
    double est_dit_ms,
    int64_t kv_bytes_to_move,
    bool release_kv_on_new,
    std::map<int, WorkerState>* ext_workers) {
    const double delta = safe_nonneg(est_dit_ms);
    const int64_t move_kv = std::max<int64_t>(0, kv_bytes_to_move);
    if (delta <= 0.0 && move_kv <= 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& w_map = ext_workers ? *ext_workers : worker_states_;

    if (delta > 0.0 && old_gpu != new_gpu) {
        if (auto it_old = w_map.find(old_gpu); it_old != w_map.end()) {
            it_old->second.queue_wait_ms = std::max(0.0, it_old->second.queue_wait_ms - delta);
        }
        if (auto it_new = w_map.find(new_gpu); it_new != w_map.end()) {
            it_new->second.queue_wait_ms += delta;
        }
    }

    if (move_kv > 0 && (old_gpu != new_gpu || release_kv_on_new)) {
        auto& raw_map = ext_workers ? ext_ledgers_[ext_workers].raw_kv_free_bytes : raw_kv_free_bytes_;
        auto& inf_map = ext_workers ? ext_ledgers_[ext_workers].inflight_kv_reserved_bytes : inflight_kv_reserved_bytes_;
        if (auto it_old = w_map.find(old_gpu); it_old != w_map.end()) {
            const int64_t cur_inf = std::max<int64_t>(0, inf_map[old_gpu] - move_kv);
            inf_map[old_gpu] = cur_inf;
            const int64_t raw_b = raw_map.count(old_gpu)
                                      ? raw_map[old_gpu]
                                      : (it_old->second.kv_free_bytes + move_kv);
            it_old->second.kv_free_bytes = std::max<int64_t>(0, raw_b - cur_inf);
        }
        if (!release_kv_on_new) {
            if (auto it_new = w_map.find(new_gpu); it_new != w_map.end()) {
                if (!raw_map.count(new_gpu)) {
                    raw_map[new_gpu] = std::max<int64_t>(0, it_new->second.kv_free_bytes);
                }
                inf_map[new_gpu] += move_kv;
                it_new->second.kv_free_bytes = std::max<int64_t>(0, it_new->second.kv_free_bytes - move_kv);
            }
        }
    }
}

double DualPathMorphRouter::analytical_crossover_kv_mib(
    double alpha,
    int64_t gen_expert_bytes,
    double dit_step1_ms,
    int src_gpu,
    int dst_gpu) const {
    WorkerState w_src;
    w_src.gpu_id = src_gpu;
    w_src.expert_alpha = alpha;

    CPTGRequestSpec req_probe;
    req_probe.req_id = "crossover_probe";
    req_probe.src_gpu = src_gpu;
    req_probe.gen_expert_bytes = (gen_expert_bytes > 0) ? gen_expert_bytes : operator_profile_.bagel_expert_bytes;
    req_probe.dit_step1_ms = (dit_step1_ms > 0.0) ? dit_step1_ms : operator_profile_.bagel_dit_512_step_ms;

    const double t_morph_ms = evaluate_path_b_morph_ms(req_probe, w_src, 0.0).first;
    const double handoff = state_handoff_ms_.value_or(topology_.handoff_ms(src_gpu, dst_gpu));
    const double kv_bytes = (std::max(0.0, t_morph_ms - handoff) / 1000.0) * topology_.effective_p2p_gbps(src_gpu, dst_gpu) * 1e9;
    return round_1(kv_bytes / static_cast<double>(kMiB));
}

std::vector<RouteDecision> DualPathMorphRouter::route_batch(
    const std::vector<CPTGRequestSpec>& requests,
    const std::map<int, WorkerState>& workers,
    double now_ms) {
    std::string mode_snap;
    PerformanceAtlas atlas_snap;
    {
        std::lock_guard<std::mutex> lock(mu_);
        mode_snap = cost_model_mode_;
        atlas_snap = atlas_;
    }
    std::map<int, WorkerState> state_copy = workers;
    std::vector<RouteDecision> decisions;
    decisions.reserve(requests.size());
    for (const auto& req : requests) {
        RouteDecision dec = decide_with_model(req, state_copy, now_ms, mode_snap, atlas_snap);
        decisions.push_back(dec);
        auto dst_it = state_copy.find(dec.dst_gpu);
        if (dst_it == state_copy.end()) continue;
        auto& dst_w = dst_it->second;
        if (dec.path == "in_place_morph") {
            const double missing = (1.0 - safe_alpha(dst_w.expert_alpha)) * static_cast<double>(std::max<int64_t>(0, req.gen_expert_bytes));
            if (missing > 0.0 && pacer_) {
                const double dma_ms = (missing / 1e9) / std::max(1.0, dec.selected_bw_gbps) * 1000.0;
                pacer_->reserve_slot(dec.dst_gpu, dma_ms, now_ms + safe_nonneg(dst_w.queue_wait_ms));
            }
            dst_w.expert_alpha = 1.0;
        } else {
            const double missing = (1.0 - safe_alpha(dst_w.expert_alpha)) * static_cast<double>(std::max<int64_t>(0, req.gen_expert_bytes));
            if (missing > 0.0) {
                if (pacer_) {
                    const int active = (pacer_->max_concurrent_per_half() == 1)
                                           ? 1
                                           : std::max(1, dst_w.active_h2d_transfers + 1);
                    const double h2d_bw = topology_.effective_h2d_gbps(dec.dst_gpu, active);
                    const double dma_ms = (missing / 1e9) / std::max(1.0, h2d_bw) * 1000.0;
                    pacer_->reserve_slot(dec.dst_gpu, dma_ms, now_ms + safe_nonneg(dst_w.queue_wait_ms));
                }
                dst_w.expert_alpha = 1.0;
            }
            dst_w.kv_free_bytes = std::max<int64_t>(0, dst_w.kv_free_bytes - std::max<int64_t>(0, req.effective_state_bytes()));
        }
        dst_w.queue_wait_ms += safe_nonneg(req.dit_step1_ms) * static_cast<double>(std::max(1, req.dit_total_steps)) * 0.85;
    }
    return decisions;
}

}  // namespace morphserve::control
