#include "morphserve/control/topology.hpp"

#include "morphserve/control/hash_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

namespace morphserve::control {

namespace {

nlohmann::json read_json_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open JSON file: " + p.string());
    return nlohmann::json::parse(in);
}

double first_num_or(const nlohmann::json& j, std::initializer_list<const char*> keys, double fallback) {
    for (const char* k : keys) {
        if (j.contains(k) && j[k].is_number()) return j[k].get<double>();
    }
    return fallback;
}

}  // namespace

double OperatorLatencyProfile::ar_tpot_ms_for(const std::string& model_family) const noexcept {
    return (model_family == "internvl_u") ? internvlu_ar_tpot_ms : ar_tpot_ms;
}

double OperatorLatencyProfile::unloaded_ar_ttft_ms(
    bool has_image,
    int num_images,
    int image_res,
    const std::string& model_family) const noexcept {
    if (!has_image && num_images <= 0) return ar_text_unloaded_ttft_ms;
    const int n_img = std::max(1, num_images);
    const double res_scale = (image_res >= 1024) ? 2.0 : 1.0;
    const double fam_scale = (model_family == "internvl_u") ? 0.70 : 1.0;
    const double per_img_ms = std::max(0.0, ar_img_512_unloaded_ttft_ms - ar_text_unloaded_ttft_ms);
    return ar_text_unloaded_ttft_ms + static_cast<double>(n_img) * per_img_ms * res_scale * fam_scale;
}

double OperatorLatencyProfile::ar_ttft_slo_for(
    bool has_image,
    int num_images,
    int image_res,
    double k_ar,
    const std::string& model_family) const noexcept {
    return round_n(k_ar * unloaded_ar_ttft_ms(has_image, num_images, image_res, model_family), 2);
}

double OperatorLatencyProfile::step_ms(const std::string& model_family, int height) const noexcept {
    const bool is_1024 = height >= 1024;
    return (model_family == "internvl_u")
               ? (is_1024 ? internvlu_dit_1024_step_ms : internvlu_dit_512_step_ms)
               : (is_1024 ? bagel_dit_1024_step_ms : bagel_dit_512_step_ms);
}

double OperatorLatencyProfile::vae_ms(const std::string& model_family, int height) const noexcept {
    const bool is_1024 = height >= 1024;
    return (model_family == "internvl_u")
               ? (is_1024 ? internvlu_vae_1024_ms : internvlu_vae_512_ms)
               : (is_1024 ? bagel_vae_1024_ms : bagel_vae_512_ms);
}

int64_t OperatorLatencyProfile::expert_bytes(const std::string& model_family) const noexcept {
    return (model_family == "internvl_u") ? internvlu_expert_bytes : bagel_expert_bytes;
}

double OperatorLatencyProfile::unloaded_dit_turn_ms(
    const std::string& model_family,
    int height,
    int steps) const noexcept {
    return static_cast<double>(std::max(1, steps)) * step_ms(model_family, height) +
           vae_ms(model_family, height) + prep_overhead_ms;
}

double OperatorLatencyProfile::dit_turn_slo_ms(
    int height,
    double k,
    const std::string& model_family,
    int steps) const noexcept {
    return round_n(k * unloaded_dit_turn_ms(model_family, height, steps), 2);
}

std::map<std::string, double> OperatorLatencyProfile::slo_thresholds_ms(
    double k,
    const std::string& model_family) const {
    const int steps = (model_family == "internvl_u") ? 16 : 20;
    return {
        {"slo_scale_k", k},
        {"ar_tpot_slo_ms", round_n(k * ar_tpot_ms_for(model_family), 2)},
        {"ar_ttft_slo_ms", round_n(750.0 * k, 2)},
        {"ar_ttft_slo_text_ms", ar_ttft_slo_for(false, 0, 512, k, model_family)},
        {"ar_ttft_slo_img512_ms", ar_ttft_slo_for(true, 1, 512, k, model_family)},
        {"ar_ttft_slo_img1024_ms", ar_ttft_slo_for(true, 1, 1024, k, model_family)},
        {"dit_512_slo_ms", dit_turn_slo_ms(512, k, model_family, steps)},
        {"dit_1024_slo_ms", dit_turn_slo_ms(1024, k, model_family, steps)},
    };
}

nlohmann::json OperatorLatencyProfile::to_json() const {
    return {
        {"ar_prefill_ms", ar_prefill_ms},
        {"ar_tpot_ms", ar_tpot_ms},
        {"internvlu_ar_tpot_ms", internvlu_ar_tpot_ms},
        {"ar_text_unloaded_ttft_ms", ar_text_unloaded_ttft_ms},
        {"ar_img_512_unloaded_ttft_ms", ar_img_512_unloaded_ttft_ms},
        {"prep_overhead_ms", prep_overhead_ms},
        {"bagel_dit_512_step_ms", bagel_dit_512_step_ms},
        {"bagel_dit_1024_step_ms", bagel_dit_1024_step_ms},
        {"bagel_vae_512_ms", bagel_vae_512_ms},
        {"bagel_vae_1024_ms", bagel_vae_1024_ms},
        {"bagel_expert_bytes", bagel_expert_bytes},
        {"internvlu_dit_512_step_ms", internvlu_dit_512_step_ms},
        {"internvlu_dit_1024_step_ms", internvlu_dit_1024_step_ms},
        {"internvlu_vae_512_ms", internvlu_vae_512_ms},
        {"internvlu_vae_1024_ms", internvlu_vae_1024_ms},
        {"internvlu_expert_bytes", internvlu_expert_bytes},
    };
}

OperatorLatencyProfile OperatorLatencyProfile::from_json(const nlohmann::json& j) {
    OperatorLatencyProfile p;
    if (!j.is_object()) return p;
    auto load = [&](const char* k, auto& dst) { dst = j.value(k, dst); };
    load("ar_prefill_ms", p.ar_prefill_ms);
    load("ar_tpot_ms", p.ar_tpot_ms);
    load("internvlu_ar_tpot_ms", p.internvlu_ar_tpot_ms);
    load("ar_text_unloaded_ttft_ms", p.ar_text_unloaded_ttft_ms);
    load("ar_img_512_unloaded_ttft_ms", p.ar_img_512_unloaded_ttft_ms);
    load("prep_overhead_ms", p.prep_overhead_ms);
    load("bagel_dit_512_step_ms", p.bagel_dit_512_step_ms);
    load("bagel_dit_1024_step_ms", p.bagel_dit_1024_step_ms);
    load("bagel_vae_512_ms", p.bagel_vae_512_ms);
    load("bagel_vae_1024_ms", p.bagel_vae_1024_ms);
    load("bagel_expert_bytes", p.bagel_expert_bytes);
    load("internvlu_dit_512_step_ms", p.internvlu_dit_512_step_ms);
    load("internvlu_dit_1024_step_ms", p.internvlu_dit_1024_step_ms);
    load("internvlu_vae_512_ms", p.internvlu_vae_512_ms);
    load("internvlu_vae_1024_ms", p.internvlu_vae_1024_ms);
    load("internvlu_expert_bytes", p.internvlu_expert_bytes);
    return p;
}

const OperatorLatencyProfile& default_operator_profile() noexcept {
    static const OperatorLatencyProfile kDefault{};
    const char* env_path = std::getenv("MORPHSERVE_OP_PROFILE_JSON");
    if (!env_path || env_path[0] == '\0') {
        return kDefault;
    }
    try {
        struct stat st = {};
        if (::stat(env_path, &st) != 0 || !S_ISREG(st.st_mode)) {
            return kDefault;
        }
#if defined(__APPLE__)
        const int64_t mtime_ns =
            static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
            static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        const int64_t mtime_ns =
            static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
            static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
        const int64_t fsize = static_cast<int64_t>(st.st_size);
        std::string key;
        key.reserve(std::strlen(env_path) + 48);
        key.append(env_path);
        key.push_back('\0');
        key.append(std::to_string(mtime_ns));
        key.push_back('\0');
        key.append(std::to_string(fsize));

        struct OpProfileCache {
            std::mutex mu;
            std::unordered_map<std::string, std::unique_ptr<OperatorLatencyProfile>> entries;
        };
        static OpProfileCache cache;
        {
            std::lock_guard<std::mutex> lock(cache.mu);
            auto it = cache.entries.find(key);
            if (it != cache.entries.end()) {
                return *it->second;
            }
        }

        const nlohmann::json parsed = read_json_file(std::filesystem::path(env_path));
        if (!parsed.is_object()) {
            return kDefault;
        }
        auto prof = std::make_unique<OperatorLatencyProfile>(OperatorLatencyProfile::from_json(parsed));
        {
            std::lock_guard<std::mutex> lock(cache.mu);
            auto [it, inserted] = cache.entries.emplace(std::move(key), std::move(prof));
            (void)inserted;
            return *it->second;
        }
    } catch (...) {
        return kDefault;
    }
}

int ClusterTopologyProfile::node_of(int gpu_id) const noexcept {
    if (gpu_id < 0) return -1;
    return gpu_id / std::max(1, gpus_per_node);
}

bool ClusterTopologyProfile::same_node(int gpu_a, int gpu_b) const noexcept {
    return node_of(gpu_a) == node_of(gpu_b);
}

const PcieHalfGroup& ClusterTopologyProfile::half_group_of(int gpu_id) const {
    for (const auto& grp : half_groups) {
        if (std::find(grp.gpu_ids.begin(), grp.gpu_ids.end(), gpu_id) != grp.gpu_ids.end()) {
            return grp;
        }
    }
    throw std::out_of_range("gpu_id=" + std::to_string(gpu_id) + " not mapped to any PcieHalfGroup");
}

int ClusterTopologyProfile::numa_node_of(int gpu_id) const { return half_group_of(gpu_id).numa_node; }

bool ClusterTopologyProfile::same_half(int gpu_a, int gpu_b) const {
    return same_node(gpu_a, gpu_b) && (half_group_of(gpu_a).group_id == half_group_of(gpu_b).group_id);
}

std::string ClusterTopologyProfile::fabric_tier(int src_gpu, int dst_gpu) const {
    if (src_gpu == dst_gpu) return "self";
    if (!same_node(src_gpu, dst_gpu)) return "inter_node";
    return same_half(src_gpu, dst_gpu) ? "intra_half" : "inter_socket";
}

double ClusterTopologyProfile::handoff_ms(int src_gpu, int dst_gpu) const noexcept {
    if (src_gpu == dst_gpu) return 0.0;
    return same_node(src_gpu, dst_gpu) ? intra_node_handoff_ms : inter_node_handoff_ms;
}

double ClusterTopologyProfile::solo_h2d_gbps(int gpu_id) const { return half_group_of(gpu_id).solo_h2d_gbps; }

double ClusterTopologyProfile::effective_h2d_gbps(int gpu_id, int active_h2d_same_half) const {
    const auto& grp = half_group_of(gpu_id);
    return std::min(grp.solo_h2d_gbps, grp.aggregate_h2d_gbps / static_cast<double>(std::max(1, active_h2d_same_half)));
}

double ClusterTopologyProfile::effective_p2p_gbps(
    int src_gpu,
    int dst_gpu,
    int concurrent_intra_half,
    int concurrent_cross_half,
    int concurrent_inter_node) const {
    const std::string tier = fabric_tier(src_gpu, dst_gpu);
    if (tier == "self") return 900.0;
    if (src_gpu < 0 || dst_gpu < 0) {
        throw std::out_of_range("ClusterTopologyProfile::effective_p2p_gbps: negative gpu_id");
    }
    const double raw = p2p_bw_gbps.at(static_cast<size_t>(src_gpu)).at(static_cast<size_t>(dst_gpu));
    double cap = 0.0;
    if (tier == "intra_half") {
        cap = intra_half_p2p_cap_gbps / static_cast<double>(std::max(1, concurrent_intra_half));
    } else if (tier == "inter_socket") {
        cap = cross_half_p2p_cap_gbps / static_cast<double>(std::max(1, concurrent_cross_half));
    } else {
        cap = inter_node_p2p_cap_gbps / static_cast<double>(std::max(1, concurrent_inter_node));
    }
    return std::max(0.5, std::min(raw, cap));
}

std::vector<int> ClusterTopologyProfile::peer_candidates(int src_gpu, bool prefer_same_half) const {
    if (num_gpus <= 0 || src_gpu < 0) return {};
    std::vector<int> peers;
    peers.reserve(static_cast<size_t>(std::max(0, num_gpus - 1)));
    for (int g = 0; g < num_gpus; ++g) {
        if (g != src_gpu) peers.push_back(g);
    }
    if (prefer_same_half) {
        auto tier_rank = [&](int g) -> int {
            const std::string t = fabric_tier(src_gpu, g);
            if (t == "intra_half") return 0;
            if (t == "inter_socket") return 1;
            if (t == "inter_node") return 2;
            return 3;
        };
        std::sort(peers.begin(), peers.end(), [&](int a, int b) {
            const int ta = tier_rank(a);
            const int tb = tier_rank(b);
            if (ta != tb) return ta < tb;
            const double raw_a = p2p_bw_gbps.at(static_cast<size_t>(src_gpu)).at(static_cast<size_t>(a));
            const double raw_b = p2p_bw_gbps.at(static_cast<size_t>(src_gpu)).at(static_cast<size_t>(b));
            const double bwa = std::isfinite(raw_a) ? raw_a : 0.0;
            const double bwb = std::isfinite(raw_b) ? raw_b : 0.0;
            if (bwa != bwb) return bwa > bwb;
            return a < b;
        });
    }
    return peers;
}

std::unordered_map<int, int> ClusterTopologyProfile::gpu_to_group_map() const {
    std::unordered_map<int, int> out;
    for (const auto& grp : half_groups) {
        for (int gid : grp.gpu_ids) out[gid] = grp.group_id;
    }
    return out;
}

nlohmann::json ClusterTopologyProfile::to_json() const {
    nlohmann::json grps = nlohmann::json::array();
    for (const auto& g : half_groups) {
        grps.push_back({
            {"group_id", g.group_id},
            {"numa_node", g.numa_node},
            {"gpu_ids", g.gpu_ids},
            {"aggregate_h2d_gbps", g.aggregate_h2d_gbps},
            {"solo_h2d_gbps", g.solo_h2d_gbps},
        });
    }
    return {
        {"num_gpus", num_gpus},
        {"gpus_per_node", gpus_per_node},
        {"gpu_names", gpu_names},
        {"half_groups", grps},
        {"intra_half_p2p_cap_gbps", intra_half_p2p_cap_gbps},
        {"cross_half_p2p_cap_gbps", cross_half_p2p_cap_gbps},
        {"inter_node_p2p_cap_gbps", inter_node_p2p_cap_gbps},
        {"intra_node_handoff_ms", intra_node_handoff_ms},
        {"inter_node_handoff_ms", inter_node_handoff_ms},
        {"p2p_bw_gbps", p2p_bw_gbps},
    };
}

ClusterTopologyProfile ClusterTopologyProfile::from_json(const nlohmann::json& j) {
    ClusterTopologyProfile out;
    out.num_gpus = j.value("num_gpus", 8);
    if (out.num_gpus < 0) {
        throw std::invalid_argument("ClusterTopologyProfile::from_json: num_gpus must be >= 0");
    }
    out.gpus_per_node = std::max(1, j.value("gpus_per_node", 8));
    if (j.contains("gpu_names") && j["gpu_names"].is_array()) {
        out.gpu_names = j["gpu_names"].get<std::vector<std::string>>();
    } else {
        out.gpu_names.assign(static_cast<size_t>(out.num_gpus), "NVIDIA A100-PCIE-40GB");
    }
    if (j.contains("half_groups") && j["half_groups"].is_array()) {
        for (const auto& gj : j["half_groups"]) {
            out.half_groups.push_back(PcieHalfGroup{
                gj.value("group_id", 0),
                gj.value("numa_node", 0),
                gj.value("gpu_ids", std::vector<int>{}),
                gj.value("aggregate_h2d_gbps", 10.35),
                gj.value("solo_h2d_gbps", 8.75),
            });
        }
    }
    out.intra_half_p2p_cap_gbps = j.value("intra_half_p2p_cap_gbps", 19.67);
    out.cross_half_p2p_cap_gbps = j.value("cross_half_p2p_cap_gbps", 9.98);
    out.inter_node_p2p_cap_gbps = j.value("inter_node_p2p_cap_gbps", 11.5);
    out.intra_node_handoff_ms = j.value("intra_node_handoff_ms", 3.0);
    out.inter_node_handoff_ms = j.value("inter_node_handoff_ms", 8.0);
    if (j.contains("p2p_bw_gbps") && j["p2p_bw_gbps"].is_array()) {
        out.p2p_bw_gbps = j["p2p_bw_gbps"].get<std::vector<std::vector<double>>>();
    }
    return out;
}

ClusterTopologyProfile ClusterTopologyProfile::a100_pcie_8gpu_default() {
    ClusterTopologyProfile prof;
    prof.num_gpus = 8;
    prof.gpu_names.assign(8, "NVIDIA A100-PCIE-40GB");
    prof.half_groups = {
        PcieHalfGroup{0, 0, {0, 1, 2, 3}, 10.35, 8.75},
        PcieHalfGroup{1, 1, {4, 5, 6, 7}, 10.40, 8.75},
    };
    prof.p2p_bw_gbps.assign(8, std::vector<double>(8, 0.0));
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            if (i == j) continue;
            const bool same = ((i < 4) && (j < 4)) || ((i >= 4) && (j >= 4));
            prof.p2p_bw_gbps[static_cast<size_t>(i)][static_cast<size_t>(j)] = same ? 10.6 : 9.55;
        }
    }
    return prof;
}

ClusterTopologyProfile ClusterTopologyProfile::from_multinode_measurements(
    int world_size,
    int gpus_per_node,
    double intra_bw,
    double socket_bw,
    double inter_bw,
    double solo_h2d_bw,
    double agg_h2d_bw,
    const std::string& gpu_name,
    double intra_handoff_ms,
    double inter_handoff_ms) {
    if (world_size <= 0) {
        throw std::invalid_argument("ClusterTopologyProfile::from_multinode_measurements: world_size must be > 0");
    }
    const int gpn = std::max(1, gpus_per_node);
    const int half_sz = std::max(1, std::min(4, (gpn >= 2) ? (gpn / 2) : 1));
    const int n_groups = std::max(1, (world_size + half_sz - 1) / half_sz);
    std::vector<PcieHalfGroup> groups;
    groups.reserve(static_cast<size_t>(n_groups));
    for (int gi = 0; gi < n_groups; ++gi) {
        std::vector<int> ids;
        for (int g = gi * half_sz; g < std::min(world_size, (gi + 1) * half_sz); ++g) ids.push_back(g);
        groups.push_back(PcieHalfGroup{gi, gi % 2, std::move(ids), agg_h2d_bw, solo_h2d_bw});
    }
    std::vector<std::vector<double>> bw_mat(
        static_cast<size_t>(world_size), std::vector<double>(static_cast<size_t>(world_size), 0.0));
    for (int s = 0; s < world_size; ++s) {
        for (int d = 0; d < world_size; ++d) {
            bw_mat[static_cast<size_t>(s)][static_cast<size_t>(d)] =
                (s == d) ? 900.0
                         : ((s / gpn) != (d / gpn) ? inter_bw
                                                   : ((s / half_sz) == (d / half_sz) ? intra_bw : socket_bw));
        }
    }
    ClusterTopologyProfile out;
    out.num_gpus = world_size;
    out.gpu_names.assign(static_cast<size_t>(world_size), gpu_name);
    out.half_groups = std::move(groups);
    out.p2p_bw_gbps = std::move(bw_mat);
    out.intra_half_p2p_cap_gbps = std::max(0.5, intra_bw);
    out.cross_half_p2p_cap_gbps = std::max(0.5, socket_bw);
    out.inter_node_p2p_cap_gbps = std::max(0.5, inter_bw);
    out.gpus_per_node = gpn;
    out.intra_node_handoff_ms = intra_handoff_ms;
    out.inter_node_handoff_ms = inter_handoff_ms;
    return out;
}

ClusterTopologyProfile ClusterTopologyProfile::from_job0c_report(const std::string& path) {
    const auto data = read_json_file(path);
    auto prof = a100_pcie_8gpu_default();
    const nlohmann::json* mat = nullptr;
    if (data.contains("p2p_matrix_gbps") && data["p2p_matrix_gbps"].is_array()) {
        mat = &data["p2p_matrix_gbps"];
    } else if (data.contains("p2p_bw_gbps") && data["p2p_bw_gbps"].is_array()) {
        mat = &data["p2p_bw_gbps"];
    } else if (data.contains("p2p") && data["p2p"].is_object() &&
               data["p2p"].contains("bandwidth_gbps") && data["p2p"]["bandwidth_gbps"].is_array()) {
        mat = &data["p2p"]["bandwidth_gbps"];
    }
    if (mat != nullptr && static_cast<int>(mat->size()) == prof.num_gpus) {
        for (int i = 0; i < prof.num_gpus; ++i) {
            const auto& row = (*mat)[static_cast<size_t>(i)];
            if (row.is_array() && static_cast<int>(row.size()) == prof.num_gpus) {
                for (int j = 0; j < prof.num_gpus; ++j) {
                    prof.p2p_bw_gbps[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                        row[static_cast<size_t>(j)].is_number() ? row[static_cast<size_t>(j)].get<double>() : 0.0;
                }
            }
        }
    }
    const nlohmann::json* h2d = nullptr;
    if (data.contains("h2d_contention") && data["h2d_contention"].is_object()) {
        h2d = &data["h2d_contention"];
    } else if (data.contains("numa_h2d") && data["numa_h2d"].is_object()) {
        h2d = &data["numa_h2d"];
    }
    if (h2d != nullptr && !h2d->empty()) {
        const double h0 = first_num_or(*h2d, {"half0_aggregate_gbps", "half0_4gpu_agg_gbps"}, 10.35);
        const double h1 = first_num_or(*h2d, {"half1_aggregate_gbps", "half1_4gpu_agg_gbps"}, 10.40);
        const double solo = first_num_or(*h2d, {"solo_gpu0_gbps", "memfd_numa0_gbps"}, 8.75);
        prof.half_groups = {
            PcieHalfGroup{0, 0, {0, 1, 2, 3}, h0 > 0.0 ? h0 : 10.35, solo > 0.0 ? solo : 8.75},
            PcieHalfGroup{1, 1, {4, 5, 6, 7}, h1 > 0.0 ? h1 : 10.40, solo > 0.0 ? solo : 8.75},
        };
    }
    return prof;
}

}  // namespace morphserve::control
