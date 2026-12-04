#pragma once

#include "morphserve/control/policy.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace morphserve::control {

// Typed per-turn input parsed once from canonical live or simulator outcome records.
struct TurnRecordInput {
    int turn_idx = 0;
    std::string modality_plan;
    std::string status = "ok";
    std::optional<double> ar_ttft_ms;
    std::vector<double> ar_tpots_ms;
    std::optional<double> ar_tpot_p95_ms;
    std::optional<double> ar_tpot_mean_ms;
    std::optional<double> ar_tpot_strict_max_ms;
    std::optional<double> dit_ms;
    int height = 0;
    int dit_steps = 0;
    std::optional<double> kv_mib;
    std::optional<bool> has_image;
    std::optional<int> num_images;
    int image_res = 0;
    bool use_prev_image = false;
    std::optional<double> queue_ms;
    std::optional<double> h2d_weight_ms;
    std::optional<double> kv_transfer_ms;
    std::optional<double> vae_ms;
    std::optional<double> preempt_yield_ms;

    static TurnRecordInput from_json(const nlohmann::json& j, int default_turn_idx);
};

// Typed per-session input parsed once from canonical live or simulator outcomes.
struct SessionOutcomeInput {
    std::string status = "error";
    std::string quadrant;
    std::string phase_label;
    double arrival_offset_s = 0.0;
    std::optional<double> e2e_ms;
    std::optional<double> active_jct_ms;
    double think_time_ms = 0.0;
    int planned_turns = 0;
    int planned_ar_turns = -1;
    int planned_dit_turns = -1;
    std::vector<double> ar_ttfts_ms;
    std::vector<double> ar_tpots_ms;
    std::vector<std::vector<double>> ar_turn_tpots_ms;
    std::vector<int> ar_turn_has_image;
    std::vector<int> ar_turn_num_images;
    std::vector<int> ar_turn_image_res;
    std::vector<double> dit_turns_ms;
    std::vector<int> dit_turn_heights;
    std::vector<int> dit_turn_steps;
    std::optional<bool> ar_slo_met;
    std::optional<bool> ar_slo_mean_tpot_met;
    std::optional<bool> ar_slo_strict_max_tpot_met;
    std::optional<bool> dit_slo_met;
    std::optional<bool> joint_slo_met;
    std::optional<double> resident_alpha_sample;
    std::optional<double> queue_ms;
    std::optional<double> h2d_weight_ms;
    std::optional<double> kv_transfer_ms;
    std::optional<double> vae_ms;
    std::optional<double> preempt_yield_ms;
    int path_a_ships = 0;
    int path_b_morphs = 0;
    int path_b_weight_morphs = 0;
    int path_b_local_hot = 0;
    int preempted_ar_turns = 0;
    int total_yields = 0;
    int oom_retries = 0;
    int cross_node_ships = 0;
    int64_t max_cross_node_ship_bytes = 0;
    std::vector<TurnRecordInput> turn_records;

    static SessionOutcomeInput from_json(const nlohmann::json& j);
};

// Typed per-worker telemetry input parsed once from live `GET_STATS` or simulator ledgers.
struct WorkerStatsInput {
    double nvml_peak_used_mib = 0.0;
    double combined_physical_mib = 0.0;
    double pytorch_reserved_mib = 0.0;
    double vmm_physical_pool_mib = 0.0;
    std::optional<double> nvml_sm_util_mean_pct;
    std::optional<double> nvml_mem_util_mean_pct;
    std::optional<double> effective_hbm_util_mean_pct;
    int oom_count = 0;
    int kv_host_swap_outs = 0;
    int kv_host_swap_ins = 0;
    int kv_host_swap_sessions = 0;
    int kv_host_swap_regions = 0;
    int64_t kv_swap_in_sessions_total = 0;
    double kv_swap_in_us_total = 0.0;
    double kv_swap_in_p95_us = 0.0;
    double kv_swap_in_mean_ms = 0.0;
    double kv_swap_in_p95_ms = 0.0;
    int kv_recompute_evictions = 0;
    int kv_recompute_restores = 0;
    double kv_recompute_total_ms = 0.0;
    int overflow_creates = 0;
    int super_to_fine_carves = 0;
    int64_t fine_to_super_coalesces = 0;
    int expert_auto_evictions_for_kv = 0;
    int expert_auto_evictions_for_transient = 0;

    static WorkerStatsInput from_json(const nlohmann::json& j);
};

// Offline Joint-SLO evaluator and canonical cluster run report aggregator.
class ReportAggregator {
public:
    static nlohmann::json evaluate_session_slos(
        const PolicyConfig& policy,
        const std::vector<double>& ar_ttfts_ms,
        const std::vector<double>& ar_tpots_ms,
        const std::vector<double>& dit_turns_ms,
        const std::vector<int>& dit_heights,
        const std::vector<int>& dit_steps,
        const std::vector<std::vector<double>>& ar_turn_tpots_ms = {},
        double slo_time_scale = 1.0,
        const std::vector<int>& ar_turn_has_image = {},
        const std::vector<int>& ar_turn_num_images = {},
        const std::vector<int>& ar_turn_image_res = {},
        double ar_tpot_time_scale = -1.0);

    // Single canonical report aggregator for live `MorphServeClusterEngine` runs.
    static nlohmann::json aggregate_cluster_run_report(
        const PolicyConfig& policy,
        const std::string& suite_name,
        double offered_qps,
        double wall_seconds,
        double host_shmem_delta_gib,
        const nlohmann::json& outcomes_array,
        const nlohmann::json& worker_stats_array,
        double slo_time_scale = 1.0,
        const nlohmann::json& sim_extra_fields = nlohmann::json::object(),
        bool include_sessions = true,
        double ar_tpot_time_scale = -1.0);
};

}  // namespace morphserve::control
