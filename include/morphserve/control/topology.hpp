#pragma once

#include "morphserve/control/hash_util.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace morphserve::control {

constexpr int64_t kMiB = 1024LL * 1024LL;
constexpr int64_t kGiB = 1024LL * 1024LL * 1024LL;

struct OperatorLatencyProfile {
    // Unified Stage-1 A100 calibrated unloaded latency truth (`results/osdi27-v2/stage1-gate/`).
    double ar_prefill_ms = 64.80;
    double ar_tpot_ms = 50.70;                  // module4-report.json unloaded_ar_tpot_p50_ms
    double internvlu_ar_tpot_ms = 44.0;         // m24-internvlu-report.json unloaded AR TPOT
    double ar_text_unloaded_ttft_ms = 125.0;    // text-only unloaded prefill + dispatch floor (2x = 250 ms)
    double ar_img_512_unloaded_ttft_ms = 1400.0; // bagel-1gpu-smoke.json 512^2 1-image prefill (~1398.31 ms)
    double prep_overhead_ms = 64.80;
    double bagel_dit_512_step_ms = 242.735;     // 20*242.735 + 52.60 + 64.80 == 4972.10 ms (module1-report.json)
    double bagel_dit_1024_step_ms = 939.804;    // 10*939.804 + 212.32 + 64.80 == 9675.16 ms (module1-report.json)
    double bagel_vae_512_ms = 52.60;
    double bagel_vae_1024_ms = 212.32;
    int64_t bagel_expert_bytes = 12446LL * kMiB;
    double internvlu_dit_512_step_ms = 145.0;   // 16-step unloaded == 2494.80 ms
    double internvlu_dit_1024_step_ms = 420.0;  // 16-step unloaded == 7124.80 ms
    double internvlu_vae_512_ms = 110.0;
    double internvlu_vae_1024_ms = 340.0;
    int64_t internvlu_expert_bytes = 4350LL * kMiB;

    double ar_tpot_ms_for(const std::string& model_family) const noexcept;
    double unloaded_ar_ttft_ms(
        bool has_image,
        int num_images = 0,
        int image_res = 512,
        const std::string& model_family = "bagel") const noexcept;
    double ar_ttft_slo_for(
        bool has_image,
        int num_images = 0,
        int image_res = 512,
        double k_ar = 2.0,
        const std::string& model_family = "bagel") const noexcept;
    double step_ms(const std::string& model_family, int height) const noexcept;
    double vae_ms(const std::string& model_family, int height) const noexcept;
    int64_t expert_bytes(const std::string& model_family) const noexcept;
    double unloaded_dit_turn_ms(const std::string& model_family, int height, int steps = 20) const noexcept;
    double dit_turn_slo_ms(
        int height,
        double k = 2.0,
        const std::string& model_family = "bagel",
        int steps = 20) const noexcept;
    std::map<std::string, double> slo_thresholds_ms(
        double k = 2.0,
        const std::string& model_family = "bagel") const;

    nlohmann::json to_json() const;
    static OperatorLatencyProfile from_json(const nlohmann::json& j);
};

const OperatorLatencyProfile& default_operator_profile() noexcept;

struct PcieHalfGroup {
    int group_id = 0;
    int numa_node = 0;
    std::vector<int> gpu_ids;
    double aggregate_h2d_gbps = 10.35;
    double solo_h2d_gbps = 8.75;
};

struct ClusterTopologyProfile {
    int num_gpus = 8;
    std::vector<std::string> gpu_names;
    std::vector<PcieHalfGroup> half_groups;
    std::vector<std::vector<double>> p2p_bw_gbps;
    double intra_half_p2p_cap_gbps = 19.67;
    double cross_half_p2p_cap_gbps = 9.98;
    double inter_node_p2p_cap_gbps = 11.5;
    int gpus_per_node = 8;
    double intra_node_handoff_ms = 3.0;
    double inter_node_handoff_ms = 8.0;

    int node_of(int gpu_id) const noexcept;
    bool same_node(int gpu_a, int gpu_b) const noexcept;
    const PcieHalfGroup& half_group_of(int gpu_id) const;
    int numa_node_of(int gpu_id) const;
    bool same_half(int gpu_a, int gpu_b) const;
    std::string fabric_tier(int src_gpu, int dst_gpu) const;
    double handoff_ms(int src_gpu, int dst_gpu) const noexcept;
    double solo_h2d_gbps(int gpu_id) const;
    double effective_h2d_gbps(int gpu_id, int active_h2d_same_half = 1) const;
    double effective_p2p_gbps(
        int src_gpu,
        int dst_gpu,
        int concurrent_intra_half = 1,
        int concurrent_cross_half = 1,
        int concurrent_inter_node = 1) const;
    std::vector<int> peer_candidates(int src_gpu, bool prefer_same_half = true) const;
    std::unordered_map<int, int> gpu_to_group_map() const;

    nlohmann::json to_json() const;
    static ClusterTopologyProfile from_json(const nlohmann::json& j);
    static ClusterTopologyProfile a100_pcie_8gpu_default();
    static ClusterTopologyProfile from_multinode_measurements(
        int world_size,
        int gpus_per_node,
        double intra_bw,
        double socket_bw,
        double inter_bw,
        double solo_h2d_bw = 8.75,
        double agg_h2d_bw = 10.35,
        const std::string& gpu_name = "NVIDIA A100-PCIE-40GB",
        double intra_handoff_ms = 3.0,
        double inter_handoff_ms = 8.0);
    static ClusterTopologyProfile from_job0c_report(const std::string& path);
};

}  // namespace morphserve::control
