#include "morphserve/control/morph_controller.hpp"

#include "morphserve/control/hash_util.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace morphserve::control {

namespace {

double sample_think_dist_s(
    const std::string& hash_key,
    double lo_s,
    double hi_s,
    const std::string& dist,
    double median_s,
    double sigma) {
    if (hi_s <= lo_s) return std::max(0.0, lo_s);
    const double eff_lo = std::max(0.0, lo_s);
    const double eff_hi = std::max(eff_lo, hi_s);
    if (dist == "constant") return std::clamp(std::max(0.0, median_s), eff_lo, eff_hi);
    if (dist == "uniform") {
        return lo_s + (static_cast<double>(md5_prefix_u32(hash_key) % 10000U) / 10000.0) * (hi_s - lo_s);
    }
    constexpr double kPi = 3.14159265358979323846;
    const double u1 = std::clamp(static_cast<double>(md5_prefix_u32(hash_key + ":a")) / 4294967296.0, 1e-6, 1.0 - 1e-6);
    const double u2 = std::clamp(static_cast<double>(md5_prefix_u32(hash_key + ":b")) / 4294967296.0, 1e-6, 1.0 - 1e-6);
    const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    return std::clamp(std::max(1e-6, median_s) * std::exp(std::max(0.0, sigma) * z), eff_lo, eff_hi);
}

struct PreparedTransition {
    CPTGRequestSpec req;
    double est_dit_ms = 0.0;
    double gamma = 1.0;
    bool is_tight_mot = true;
};

PreparedTransition prepare_transition_request(
    const PolicyConfig& policy,
    const OperatorLatencyProfile& op_prof,
    const std::string& session_id,
    int turn_idx,
    int attempt,
    int src_gpu,
    int64_t state_bytes,
    int height,
    int dit_steps,
    double causal_gamma,
    std::optional<int64_t> gen_expert_bytes_override,
    std::optional<double> dit_step1_ms_override,
    std::optional<double> est_dit_ms_override) {
    PreparedTransition prep;
    const std::string arch = policy.cptg_architecture();
    prep.is_tight_mot = (arch == "tight_mot");
    const std::string fam = (arch == "bridge_mllm_dit") ? "internvl_u" : "bagel";
    prep.gamma = std::max(1.0, causal_gamma);

    prep.req.req_id = session_id + "_t" + std::to_string(turn_idx) + "_a" + std::to_string(attempt);
    prep.req.src_gpu = src_gpu;
    prep.req.architecture = arch;
    prep.req.model_family = fam;
    prep.req.gen_expert_bytes = gen_expert_bytes_override.value_or(op_prof.expert_bytes(fam));
    prep.req.dit_step1_ms = dit_step1_ms_override.value_or(op_prof.step_ms(fam, height));
    prep.req.dit_total_steps = dit_steps;
    prep.req.resolution = height;
    prep.req.interleaved_roundtrip_gamma = prep.gamma;
    if (arch == "bridge_mllm_dit") {
        prep.req.kv_bytes = prep.req.bridge_bytes = std::max<int64_t>(state_bytes, 64LL * 1024LL);
    } else {
        prep.req.kv_bytes = std::max<int64_t>(state_bytes, 1LL * kMiB);
    }
    const std::string est_fam = (policy.model_family == "internvl_u") ? "internvl_u" : "bagel";
    prep.est_dit_ms = est_dit_ms_override.value_or(op_prof.unloaded_dit_turn_ms(est_fam, height, dit_steps));
    return prep;
}

TurnTransitionPlan finalize_transition_plan(
    RouteDecision dec,
    const std::string& ship_mode,
    const PreparedTransition& prep,
    const std::string& base_ctx_id,
    int turn_idx,
    int src_gpu) {
    const int dst_gpu = dec.dst_gpu;
    const bool ephemeral = (ship_mode == "nccl_static" || ship_mode == "shm_static");
    TurnTransitionPlan out;
    out.decision = std::move(dec);
    out.ship_mode = ship_mode;
    out.src_gpu = src_gpu;
    out.dst_gpu = dst_gpu;
    out.est_dit_ms = prep.est_dit_ms;
    out.reserved_kv_bytes = (ship_mode != "none" && dst_gpu != src_gpu) ? prep.req.effective_state_bytes() : 0;
    out.interleaved_roundtrip_gamma = prep.gamma;
    out.ephemeral_gen_ctx = ephemeral;
    out.needs_return_ship = ephemeral && prep.is_tight_mot;
    out.release_src_on_fwd = (ship_mode == "nccl_dual") || (ephemeral && prep.is_tight_mot);
    out.include_cfg_dup_on_wire = false;
    out.dit_ctx_id = ephemeral ? (base_ctx_id + "_gen_t" + std::to_string(turn_idx)) : base_ctx_id;
    return out;
}

}  // namespace

nlohmann::json TurnTransitionPlan::to_json() const {
    return {
        {"decision", decision.to_json()},
        {"ship_mode", ship_mode},
        {"src_gpu", src_gpu},
        {"dst_gpu", dst_gpu},
        {"est_dit_ms", est_dit_ms},
        {"reserved_kv_bytes", reserved_kv_bytes},
        {"interleaved_roundtrip_gamma", interleaved_roundtrip_gamma},
        {"ephemeral_gen_ctx", ephemeral_gen_ctx},
        {"needs_return_ship", needs_return_ship},
        {"release_src_on_fwd", release_src_on_fwd},
        {"include_cfg_dup_on_wire", include_cfg_dup_on_wire},
        {"dit_ctx_id", dit_ctx_id},
    };
}

MorphControlEngine::MorphControlEngine(
    PolicyConfig policy,
    ClusterTopologyProfile topology,
    std::shared_ptr<DualPathMorphRouter> router)
    : policy_(std::move(policy)),
      topology_(std::move(topology)),
      router_(router ? std::move(router)
                     : std::make_shared<DualPathMorphRouter>(
                           topology_, nullptr, default_operator_profile(), std::nullopt, 12.0, 0.90,
                           true, true, 128LL * kMiB, policy_.cost_model_mode)) {}

PreemptEdfController MorphControlEngine::make_edf_controller(
    int num_layers,
    double tpot_slo_ms,
    double init_layer_ms,
    double init_ar_step_ms,
    double time_scale,
    int max_microbatch_cap) noexcept {
    return PreemptEdfController(
        num_layers, tpot_slo_ms, 12.0 * ((time_scale > 0.0) ? time_scale : 1.0),
        init_layer_ms, init_ar_step_ms, max_microbatch_cap);
}

void MorphControlEngine::observe_dit_turn(const std::string& session_id, const std::string& modality_plan) {
    std::lock_guard<std::mutex> lock(causal_mu_);
    if (session_id.empty()) return;
    if (active_dit_sessions_.count(session_id) > 0) {
        const uint8_t is_edit = (modality_plan == "dit_edit") ? 1 : 0;
        if (edit_cont_window_.size() >= kEditContWindowSize) {
            edit_cont_pos_ -= edit_cont_window_.front();
            edit_cont_window_.pop_front();
        }
        edit_cont_window_.push_back(is_edit);
        edit_cont_pos_ += is_edit;
    }
    active_dit_sessions_.insert(session_id);
}

void MorphControlEngine::observe_session_end(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(causal_mu_);
    if (!session_id.empty() && active_dit_sessions_.erase(session_id) > 0) {
        if (edit_cont_window_.size() >= kEditContWindowSize) {
            edit_cont_pos_ -= edit_cont_window_.front();
            edit_cont_window_.pop_front();
        }
        edit_cont_window_.push_back(0);
    }
}

double MorphControlEngine::estimated_edit_continuation_prob() const noexcept {
    std::lock_guard<std::mutex> lock(causal_mu_);
    return (1.0 + static_cast<double>(edit_cont_pos_)) / (2.0 + static_cast<double>(edit_cont_window_.size()));
}

double MorphControlEngine::deterministic_think_s(const std::string& session_id, int turn_idx, double lo_s, double hi_s) {
    return sample_think_dist_s(session_id + ":" + std::to_string(turn_idx), lo_s, hi_s, "uniform", 0.0, 0.0);
}

double MorphControlEngine::deterministic_think_ms_sim(int sid, int turn_idx, double lo_s, double hi_s) {
    return sample_think_dist_s("sim_" + std::to_string(sid) + "_" + std::to_string(turn_idx), lo_s, hi_s, "uniform", 0.0, 0.0) * 1000.0;
}

double MorphControlEngine::deterministic_think_dist_s(
    const std::string& session_id, int turn_idx, double lo_s, double hi_s,
    const std::string& dist, double median_s, double sigma) {
    return sample_think_dist_s(session_id + ":" + std::to_string(turn_idx), lo_s, hi_s, dist, median_s, sigma);
}

double MorphControlEngine::deterministic_think_dist_ms_sim(
    int sid, int turn_idx, double lo_s, double hi_s,
    const std::string& dist, double median_s, double sigma) {
    return sample_think_dist_s("sim_" + std::to_string(sid) + "_" + std::to_string(turn_idx), lo_s, hi_s, dist, median_s, sigma) * 1000.0;
}

TurnTransitionPlan MorphControlEngine::plan_turn_transition(
    const std::string& session_id,
    const std::string& base_ctx_id,
    int turn_idx,
    int attempt,
    int src_gpu,
    int64_t state_bytes,
    const std::string& modality_plan,
    int height,
    int dit_steps,
    double now_ms,
    const std::map<int, bool>& gpu_busy,
    bool src_lock_held,
    const std::map<int, double>& feasible_queue_wait_ms) {
    if (attempt == 0) observe_dit_turn(session_id, modality_plan);
    PreparedTransition prep = prepare_transition_request(
        policy_, router_->operator_profile(), session_id, turn_idx, attempt, src_gpu, state_bytes,
        height, dit_steps, causal_roundtrip_gamma(), std::nullopt, std::nullopt, std::nullopt);
    if (src_lock_held) {
        prep.req.src_hold_credit_ms = prep.est_dit_ms;
        prep.req.src_lock_held = true;
    }
    auto [dec, ship_mode] = router_->plan_and_reserve_transition(
        policy_.routing_mode, policy_.static_und_ranks, policy_.static_gen_ranks,
        prep.req, prep.est_dit_ms, nullptr, gpu_busy, policy_.use_h2d_pacer, now_ms, feasible_queue_wait_ms);
    return finalize_transition_plan(std::move(dec), ship_mode, prep, base_ctx_id, turn_idx, src_gpu);
}

TurnTransitionPlan MorphControlEngine::plan_turn_transition_readonly(
    const std::string& session_id,
    const std::string& base_ctx_id,
    int turn_idx,
    int attempt,
    int src_gpu,
    int64_t state_bytes,
    const std::string& /*modality_plan*/,
    int height,
    int dit_steps,
    double now_ms,
    const std::map<int, WorkerState>* ext_workers,
    const std::map<int, bool>& gpu_busy,
    std::optional<int64_t> gen_expert_bytes_override,
    std::optional<double> dit_step1_ms_override,
    std::optional<double> est_dit_ms_override) const {
    const PreparedTransition prep = prepare_transition_request(
        policy_, router_->operator_profile(), session_id, turn_idx, attempt, src_gpu, state_bytes,
        height, dit_steps, causal_roundtrip_gamma(), gen_expert_bytes_override, dit_step1_ms_override, est_dit_ms_override);
    auto [dec, ship_mode] = router_->plan_transition_readonly(
        policy_.routing_mode, policy_.static_und_ranks, policy_.static_gen_ranks,
        prep.req, prep.est_dit_ms, ext_workers, gpu_busy, now_ms);
    return finalize_transition_plan(std::move(dec), ship_mode, prep, base_ctx_id, turn_idx, src_gpu);
}

nlohmann::json MorphControlEngine::evaluate_session_slos(
    const PolicyConfig& policy,
    const std::vector<double>& ar_ttfts_ms,
    const std::vector<double>& ar_tpots_ms,
    const std::vector<double>& dit_turns_ms,
    const std::vector<int>& dit_heights,
    const std::vector<int>& dit_steps,
    const std::vector<std::vector<double>>& ar_turn_tpots_ms,
    double slo_time_scale,
    const std::vector<int>& ar_turn_has_image,
    const std::vector<int>& ar_turn_num_images,
    const std::vector<int>& ar_turn_image_res,
    double ar_tpot_time_scale) {
    return ReportAggregator::evaluate_session_slos(
        policy, ar_ttfts_ms, ar_tpots_ms, dit_turns_ms, dit_heights, dit_steps, ar_turn_tpots_ms,
        slo_time_scale, ar_turn_has_image, ar_turn_num_images, ar_turn_image_res, ar_tpot_time_scale);
}

nlohmann::json MorphControlEngine::aggregate_cluster_run_report(
    const PolicyConfig& policy,
    const std::string& suite_name,
    double offered_qps,
    double wall_seconds,
    double host_shmem_delta_gib,
    const nlohmann::json& outcomes_array,
    const nlohmann::json& worker_stats_array,
    double slo_time_scale,
    const nlohmann::json& sim_extra_fields,
    bool include_sessions,
    double ar_tpot_time_scale) {
    return ReportAggregator::aggregate_cluster_run_report(
        policy, suite_name, offered_qps, wall_seconds, host_shmem_delta_gib, outcomes_array,
        worker_stats_array, slo_time_scale, sim_extra_fields, include_sessions, ar_tpot_time_scale);
}

}  // namespace morphserve::control
