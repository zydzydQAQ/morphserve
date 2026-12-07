#include "morphserve/control/policy.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace morphserve::control {

namespace {

void set_non_morphserve_baseline_defaults(PolicyConfig& cfg, int num_gpus, double init_alpha) {
    cfg.routing_mode = "sticky_least_loaded";
    cfg.use_tripool_vmm = false;
    cfg.use_expert_pager = false;
    cfg.use_scoped_vae = false;
    cfg.use_shared_numa_mirror = false;
    cfg.use_h2d_pacer = false;
    cfg.use_module3_cow_loopback = false;
    cfg.use_cow_cfg.reset();
    cfg.use_gpu_loopback.reset();
    cfg.lazy_host_mirror.reset();
    cfg.use_naive_offload = false;
    cfg.kv_vmm_only = false;
    cfg.use_idle_kv_swap = false;
    cfg.batch_invariant_decode = false;
    cfg.enable_work_stealing = false;
    cfg.enable_speculative_loopback = false;
    cfg.enable_soft_role_affinity = false;
    cfg.enable_graceful_admission_control = false;
    cfg.enable_dit_slo_preempt_guard = false;
    cfg.preemption_mode = "non_preemptive";
    cfg.cost_model_mode = "legacy_analytical";
    cfg.gpu_queue_mode = "fcfs";
    cfg.gpu_queue_max_aging_ms = 45000.0;
    cfg.gpu_queue_max_bypasses = 5;
    cfg.kv_eviction_mode = "swap";
    for (int g = 0; g < num_gpus; ++g) cfg.initial_alphas[g] = init_alpha;
}

void configure_static_fission_ranks(PolicyConfig& cfg, const std::string& policy_name, int num_gpus) {
    if (num_gpus < 2) throw std::invalid_argument(policy_name + " requires >= 2 GPUs");
    cfg.static_und_ranks.clear();
    cfg.static_gen_ranks.clear();
    set_non_morphserve_baseline_defaults(cfg, num_gpus, 1.0);
    cfg.routing_mode = "static_nccl_fission";

    if (policy_name == "static_2und_6gen" || policy_name == "static_2u6g_kvswap") {
        if (num_gpus >= 8 && (num_gpus % 8) == 0) {
            for (int g = 0; g < num_gpus; ++g) {
                const int r = g % 8;
                ((r == 0 || r == 4) ? cfg.static_und_ranks : cfg.static_gen_ranks).push_back(g);
            }
        } else {
            const int q = (num_gpus >= 4 && (num_gpus % 4) == 0) ? (num_gpus / 4) : 1;
            for (int g = 0; g < num_gpus; ++g) {
                (g < q ? cfg.static_und_ranks : cfg.static_gen_ranks).push_back(g);
            }
        }
    } else if (policy_name == "static_6und_2gen" || policy_name == "static_6u2g_kvswap") {
        if (num_gpus >= 8 && (num_gpus % 8) == 0) {
            for (int g = 0; g < num_gpus; ++g) {
                const int r = g % 8;
                ((r == 3 || r == 7) ? cfg.static_gen_ranks : cfg.static_und_ranks).push_back(g);
            }
        } else {
            const int cut = (num_gpus >= 4 && (num_gpus % 4) == 0) ? (3 * (num_gpus / 4)) : (num_gpus - 1);
            for (int g = 0; g < num_gpus; ++g) {
                (g < cut ? cfg.static_und_ranks : cfg.static_gen_ranks).push_back(g);
            }
        }
    } else {
        // `static_nccl_fission`, `static_nccl_fission_kvswap`, `static_4und_4gen`, and `static_4u4g_kvswap` (50/50 split)
        if (num_gpus >= 8 && (num_gpus % 8) == 0) {
            for (int g = 0; g < num_gpus; ++g) {
                const int r = g % 8;
                ((r == 0 || r == 1 || r == 4 || r == 5) ? cfg.static_und_ranks : cfg.static_gen_ranks).push_back(g);
            }
        } else {
            const int half = num_gpus / 2;
            for (int g = 0; g < num_gpus; ++g) {
                (g < half ? cfg.static_und_ranks : cfg.static_gen_ranks).push_back(g);
            }
        }
    }
    for (int g : cfg.static_und_ranks) cfg.initial_alphas[g] = 0.0;
}

template <typename T>
nlohmann::json opt_to_json(const std::optional<T>& o) {
    return o.has_value() ? nlohmann::json(*o) : nlohmann::json(nullptr);
}

void apply_policy_overrides(PolicyConfig& cfg, const nlohmann::json& j) {
    if (!j.is_object()) return;
    using Setter = std::function<void(PolicyConfig&, const nlohmann::json&)>;
    auto opt_setter = [](auto member) -> Setter {
        return [member](PolicyConfig& c, const nlohmann::json& v) {
            using OptT = std::decay_t<decltype(c.*member)>;
            if (v.is_null()) (c.*member).reset();
            else (c.*member) = v.get<typename OptT::value_type>();
        };
    };
    auto val_setter = [](auto member) -> Setter {
        return [member](PolicyConfig& c, const nlohmann::json& v) {
            if (!v.is_null()) c.*member = v.get<std::decay_t<decltype(c.*member)>>();
        };
    };
    static const std::unordered_map<std::string, Setter> kSetters = {
        {"cptg_arch_override", opt_setter(&PolicyConfig::cptg_arch_override)},
        {"vendor_dir", opt_setter(&PolicyConfig::vendor_dir)},
        {"dit_turn_slo_override_ms", opt_setter(&PolicyConfig::dit_turn_slo_override_ms)},
        {"gpu_memory_fraction", opt_setter(&PolicyConfig::gpu_memory_fraction)},
        {"gpu_memory_quota_mib", opt_setter(&PolicyConfig::gpu_memory_quota_mib)},
        {"policy_name", val_setter(&PolicyConfig::policy_name)},
        {"num_gpus", val_setter(&PolicyConfig::num_gpus)},
        {"model_family", val_setter(&PolicyConfig::model_family)},
        {"routing_mode", val_setter(&PolicyConfig::routing_mode)},
        {"use_tripool_vmm", val_setter(&PolicyConfig::use_tripool_vmm)},
        {"use_expert_pager", val_setter(&PolicyConfig::use_expert_pager)},
        {"use_scoped_vae", val_setter(&PolicyConfig::use_scoped_vae)},
        {"use_shared_numa_mirror", val_setter(&PolicyConfig::use_shared_numa_mirror)},
        {"use_h2d_pacer", val_setter(&PolicyConfig::use_h2d_pacer)},
        {"use_module3_cow_loopback", val_setter(&PolicyConfig::use_module3_cow_loopback)},
        {"use_cow_cfg", opt_setter(&PolicyConfig::use_cow_cfg)},
        {"use_gpu_loopback", opt_setter(&PolicyConfig::use_gpu_loopback)},
        {"lazy_host_mirror", opt_setter(&PolicyConfig::lazy_host_mirror)},
        {"allow_cascade_cfg_split", val_setter(&PolicyConfig::allow_cascade_cfg_split)},
        {"use_naive_offload", val_setter(&PolicyConfig::use_naive_offload)},
        {"kv_vmm_only", val_setter(&PolicyConfig::kv_vmm_only)},
        {"use_idle_kv_swap", val_setter(&PolicyConfig::use_idle_kv_swap)},
        {"batch_invariant_decode", val_setter(&PolicyConfig::batch_invariant_decode)},
        {"enable_work_stealing", val_setter(&PolicyConfig::enable_work_stealing)},
        {"enable_speculative_loopback", val_setter(&PolicyConfig::enable_speculative_loopback)},
        {"enable_soft_role_affinity", val_setter(&PolicyConfig::enable_soft_role_affinity)},
        {"enable_graceful_admission_control", val_setter(&PolicyConfig::enable_graceful_admission_control)},
        {"enable_dit_slo_preempt_guard", val_setter(&PolicyConfig::enable_dit_slo_preempt_guard)},
        {"preemption_mode", val_setter(&PolicyConfig::preemption_mode)},
        {"cost_model_mode", val_setter(&PolicyConfig::cost_model_mode)},
        {"gpu_queue_mode", val_setter(&PolicyConfig::gpu_queue_mode)},
        {"gpu_queue_max_aging_ms", val_setter(&PolicyConfig::gpu_queue_max_aging_ms)},
        {"gpu_queue_max_bypasses", val_setter(&PolicyConfig::gpu_queue_max_bypasses)},
        {"kv_eviction_mode", val_setter(&PolicyConfig::kv_eviction_mode)},
        {"max_ar_batch_size",
         [](PolicyConfig& c, const nlohmann::json& v) {
             if (!v.is_null()) c.max_ar_batch_size = std::max(1, v.get<int>());
         }},
        {"static_und_ranks", val_setter(&PolicyConfig::static_und_ranks)},
        {"static_gen_ranks", val_setter(&PolicyConfig::static_gen_ranks)},
        {"initial_alphas",
         [](PolicyConfig& c, const nlohmann::json& v) {
             if (v.is_object()) {
                 c.initial_alphas.clear();
                 for (auto it = v.begin(); it != v.end(); ++it) {
                     c.initial_alphas[std::stoi(it.key())] = it.value().get<double>();
                 }
             }
         }},
        {"slo_scale_k", val_setter(&PolicyConfig::slo_scale_k)},
        {"dit_slo_scale_k", val_setter(&PolicyConfig::dit_slo_scale_k)},
        {"ar_tpot_slo_ms", val_setter(&PolicyConfig::ar_tpot_slo_ms)},
        {"ar_ttft_slo_ms", val_setter(&PolicyConfig::ar_ttft_slo_ms)},
        {"dit_512_slo_ms", val_setter(&PolicyConfig::dit_512_slo_ms)},
        {"dit_1024_slo_ms", val_setter(&PolicyConfig::dit_1024_slo_ms)},
        {"max_oom_retries", val_setter(&PolicyConfig::max_oom_retries)},
        {"inter_turn_think_s_range",
         [](PolicyConfig& c, const nlohmann::json& v) {
             if (v.is_array() && v.size() == 2) {
                 c.inter_turn_think_s_range = {v[0].get<double>(), v[1].get<double>()};
             }
         }},
        {"think_time_dist", val_setter(&PolicyConfig::think_time_dist)},
        {"think_time_median_s", val_setter(&PolicyConfig::think_time_median_s)},
        {"think_time_sigma", val_setter(&PolicyConfig::think_time_sigma)},
        {"ar_tpot_slo_mode", val_setter(&PolicyConfig::ar_tpot_slo_mode)},
        {"steady_window_mode", val_setter(&PolicyConfig::steady_window_mode)},
        {"warmup_window_s", val_setter(&PolicyConfig::warmup_window_s)},
        {"steady_window_s", val_setter(&PolicyConfig::steady_window_s)},
        {"cooldown_s", val_setter(&PolicyConfig::cooldown_s)},
        {"steady_state_trim_frac", val_setter(&PolicyConfig::steady_state_trim_frac)},
        {"super_pool_mib", val_setter(&PolicyConfig::super_pool_mib)},
        {"fine_kv_pool_mib", val_setter(&PolicyConfig::fine_kv_pool_mib)},
        {"super_handle_mib", val_setter(&PolicyConfig::super_handle_mib)},
        {"transient_va_gib", val_setter(&PolicyConfig::transient_va_gib)},
        {"kv_va_gib", val_setter(&PolicyConfig::kv_va_gib)},
        {"allow_vmm_overflow", val_setter(&PolicyConfig::allow_vmm_overflow)},
    };
    for (auto it = j.begin(); it != j.end(); ++it) {
        auto sit = kSetters.find(it.key());
        if (sit == kSetters.end()) throw std::invalid_argument("unknown EnginePolicyConfig field: " + it.key());
        sit->second(cfg, it.value());
    }
}

}  // namespace

bool is_valid_policy_name(const std::string& policy_name) noexcept {
    auto in = [&](const auto& arr) {
        return std::any_of(arr.begin(), arr.end(), [&](const char* n) { return policy_name == n; });
    };
    return in(kValidPolicies) || in(kStaticSplitPolicies) || in(kVariantPolicies);
}

std::string PolicyConfig::cptg_architecture() const {
    if (cptg_arch_override.has_value() && !cptg_arch_override->empty()) return *cptg_arch_override;
    return (model_family == "internvl_u") ? "bridge_mllm_dit" : "tight_mot";
}

std::string PolicyConfig::role_of(int rank) const {
    if (std::find(static_und_ranks.begin(), static_und_ranks.end(), rank) != static_und_ranks.end()) return "und";
    if (std::find(static_gen_ranks.begin(), static_gen_ranks.end(), rank) != static_gen_ranks.end()) return "gen";
    auto it = initial_alphas.find(rank);
    const double alpha = (it != initial_alphas.end()) ? it->second : 1.0;
    if (alpha >= 0.99) return use_expert_pager ? "hybrid" : "gen";
    if (alpha <= 0.01) return "und";
    return "hybrid";
}

double PolicyConfig::dit_turn_slo_for(int height, int steps, std::optional<double> k_opt) const {
    if (dit_turn_slo_override_ms.has_value() && !k_opt.has_value()) return *dit_turn_slo_override_ms;
    const double eff_k = k_opt.has_value() ? *k_opt : dit_slo_scale_k;
    return default_operator_profile().dit_turn_slo_ms(
        height, eff_k, (model_family == "internvl_u") ? "internvl_u" : "bagel", steps);
}

double PolicyConfig::ar_ttft_slo_for(
    bool has_image,
    int num_images,
    int image_res,
    std::optional<double> k_opt) const {
    return default_operator_profile().ar_ttft_slo_for(
        has_image,
        num_images,
        image_res,
        k_opt.has_value() ? *k_opt : slo_scale_k,
        (model_family == "internvl_u") ? "internvl_u" : "bagel");
}

nlohmann::json PolicyConfig::to_json() const {
    nlohmann::json alphas = nlohmann::json::object();
    for (const auto& [k, v] : initial_alphas) alphas[std::to_string(k)] = v;
    return {
        {"policy_name", policy_name},
        {"num_gpus", num_gpus},
        {"model_family", model_family},
        {"cptg_arch_override", opt_to_json(cptg_arch_override)},
        {"vendor_dir", opt_to_json(vendor_dir)},
        {"routing_mode", routing_mode},
        {"use_tripool_vmm", use_tripool_vmm},
        {"use_expert_pager", use_expert_pager},
        {"use_scoped_vae", use_scoped_vae},
        {"use_shared_numa_mirror", use_shared_numa_mirror},
        {"use_h2d_pacer", use_h2d_pacer},
        {"use_module3_cow_loopback", use_module3_cow_loopback},
        {"use_cow_cfg", opt_to_json(use_cow_cfg)},
        {"use_gpu_loopback", opt_to_json(use_gpu_loopback)},
        {"lazy_host_mirror", opt_to_json(lazy_host_mirror)},
        {"allow_cascade_cfg_split", allow_cascade_cfg_split},
        {"use_naive_offload", use_naive_offload},
        {"kv_vmm_only", kv_vmm_only},
        {"use_idle_kv_swap", use_idle_kv_swap},
        {"batch_invariant_decode", batch_invariant_decode},
        {"enable_work_stealing", enable_work_stealing},
        {"enable_speculative_loopback", enable_speculative_loopback},
        {"enable_soft_role_affinity", enable_soft_role_affinity},
        {"enable_graceful_admission_control", enable_graceful_admission_control},
        {"enable_dit_slo_preempt_guard", enable_dit_slo_preempt_guard},
        {"preemption_mode", preemption_mode},
        {"cost_model_mode", cost_model_mode},
        {"gpu_queue_mode", gpu_queue_mode},
        {"gpu_queue_max_aging_ms", gpu_queue_max_aging_ms},
        {"gpu_queue_max_bypasses", gpu_queue_max_bypasses},
        {"kv_eviction_mode", kv_eviction_mode},
        {"max_ar_batch_size", max_ar_batch_size},
        {"static_und_ranks", static_und_ranks},
        {"static_gen_ranks", static_gen_ranks},
        {"initial_alphas", alphas},
        {"slo_scale_k", slo_scale_k},
        {"dit_slo_scale_k", dit_slo_scale_k},
        {"ar_tpot_slo_ms", ar_tpot_slo_ms},
        {"ar_ttft_slo_ms", ar_ttft_slo_ms},
        {"dit_512_slo_ms", dit_512_slo_ms},
        {"dit_1024_slo_ms", dit_1024_slo_ms},
        {"dit_turn_slo_override_ms", opt_to_json(dit_turn_slo_override_ms)},
        {"max_oom_retries", max_oom_retries},
        {"inter_turn_think_s_range", nlohmann::json::array({inter_turn_think_s_range.first, inter_turn_think_s_range.second})},
        {"think_time_dist", think_time_dist},
        {"think_time_median_s", think_time_median_s},
        {"think_time_sigma", think_time_sigma},
        {"ar_tpot_slo_mode", ar_tpot_slo_mode},
        {"steady_window_mode", steady_window_mode},
        {"warmup_window_s", warmup_window_s},
        {"steady_window_s", steady_window_s},
        {"cooldown_s", cooldown_s},
        {"steady_state_trim_frac", steady_state_trim_frac},
        {"gpu_memory_fraction", opt_to_json(gpu_memory_fraction)},
        {"gpu_memory_quota_mib", opt_to_json(gpu_memory_quota_mib)},
        {"super_pool_mib", super_pool_mib},
        {"fine_kv_pool_mib", fine_kv_pool_mib},
        {"super_handle_mib", super_handle_mib},
        {"transient_va_gib", transient_va_gib},
        {"kv_va_gib", kv_va_gib},
        {"allow_vmm_overflow", allow_vmm_overflow},
    };
}

PolicyConfig PolicyConfig::from_json(const nlohmann::json& j) {
    PolicyConfig cfg;
    apply_policy_overrides(cfg, j);
    return cfg;
}

PolicyConfig PolicyConfig::from_preset(
    const std::string& policy_name,
    int num_gpus,
    const nlohmann::json& overrides) {
    if (!is_valid_policy_name(policy_name)) throw std::invalid_argument("unsupported policy_name=" + policy_name);
    if (num_gpus < 1) throw std::invalid_argument("num_gpus must be >= 1");

    const bool has_ov = overrides.is_object();
    const std::string fam =
        (has_ov && overrides.contains("model_family") && overrides["model_family"].is_string())
            ? overrides["model_family"].get<std::string>()
            : "bagel";
    const bool has_k_ov = has_ov && overrides.contains("slo_scale_k") && overrides["slo_scale_k"].is_number();
    const double k_val = has_k_ov ? overrides["slo_scale_k"].get<double>() : 2.0;
    const double k_dit_val =
        (has_ov && overrides.contains("dit_slo_scale_k") && overrides["dit_slo_scale_k"].is_number())
            ? overrides["dit_slo_scale_k"].get<double>()
            : (has_k_ov ? k_val : 3.0);
    const std::string eff_fam = (fam == "internvl_u") ? "internvl_u" : "bagel";
    const auto ar_slo_map = default_operator_profile().slo_thresholds_ms(k_val, eff_fam);
    const auto dit_slo_map = default_operator_profile().slo_thresholds_ms(k_dit_val, eff_fam);

    PolicyConfig cfg;
    cfg.policy_name = policy_name;
    cfg.num_gpus = num_gpus;
    cfg.model_family = fam;
    cfg.allow_cascade_cfg_split = false;
    cfg.slo_scale_k = k_val;
    cfg.dit_slo_scale_k = k_dit_val;
    cfg.ar_tpot_slo_ms = ar_slo_map.at("ar_tpot_slo_ms");
    cfg.ar_ttft_slo_ms = ar_slo_map.at("ar_ttft_slo_ms");
    cfg.dit_512_slo_ms = dit_slo_map.at("dit_512_slo_ms");
    cfg.dit_1024_slo_ms = dit_slo_map.at("dit_1024_slo_ms");
    cfg.inter_turn_think_s_range = (fam == "synthetic") ? std::make_pair(0.002, 0.005) : std::make_pair(2.0, 25.0);
    cfg.think_time_dist = (fam == "synthetic") ? "uniform" : "lognormal";
    cfg.think_time_median_s = (fam == "synthetic") ? 0.003 : 6.0;
    cfg.think_time_sigma = 0.75;
    cfg.ar_tpot_slo_mode = "turn_p95";
    cfg.steady_window_mode = "time";
    cfg.warmup_window_s = 60.0;
    cfg.steady_window_s = 150.0;
    cfg.cooldown_s = 30.0;

    const bool has_mem_frac = has_ov && overrides.contains("gpu_memory_fraction") && overrides["gpu_memory_fraction"].is_number();
    const bool has_quota_mib = has_ov && overrides.contains("gpu_memory_quota_mib") && overrides["gpu_memory_quota_mib"].is_number();
    const bool is_ivlu_capped = (fam == "internvl_u") &&
        ((has_mem_frac && overrides["gpu_memory_fraction"].get<double>() <= 0.5) ||
         (has_quota_mib && overrides["gpu_memory_quota_mib"].get<double>() > 0.0 &&
          overrides["gpu_memory_quota_mib"].get<double>() <= 20480.0));
    const bool is_bagel_capped = (fam == "bagel") &&
        ((has_quota_mib && overrides["gpu_memory_quota_mib"].get<double>() > 0.0) ||
         (has_mem_frac && overrides["gpu_memory_fraction"].get<double>() < 0.999));

    if (policy_name == "morphserve" || policy_name == "morphserve_kv_recompute" ||
        policy_name == "no_dit_slo_guard" || policy_name == "no_m2_dual_path" ||
        policy_name == "no_m2_dualpath" || policy_name == "no_m2_pacer_numa" ||
        policy_name == "no_pacer_only" || policy_name == "no_numa_only" ||
        policy_name == "no_substep_preempt" || policy_name == "no_queue_sched") {
        for (int g = 0; g < num_gpus; ++g) cfg.initial_alphas[g] = 1.0;
        cfg.routing_mode = (num_gpus >= 2) ? "dual_path" : "sticky_least_loaded";
        cfg.use_tripool_vmm = true;
        cfg.use_expert_pager = true;
        cfg.use_scoped_vae = true;
        cfg.use_shared_numa_mirror = (num_gpus >= 2);
        cfg.use_h2d_pacer = (num_gpus >= 2);
        cfg.use_module3_cow_loopback = (fam != "internvl_u");
        cfg.use_naive_offload = false;
        cfg.kv_vmm_only = false;
        cfg.use_idle_kv_swap = true;
        cfg.batch_invariant_decode = false;
        cfg.enable_work_stealing = (cfg.routing_mode == "dual_path");
        cfg.enable_speculative_loopback = false;  // Gate 2B empirically proved speculative loopback is net-negative under load (-2.2 pp Turn SLO).
        cfg.enable_soft_role_affinity = false;
        cfg.enable_graceful_admission_control = false;
        cfg.enable_dit_slo_preempt_guard = false;
        cfg.preemption_mode = (fam == "internvl_u" && is_ivlu_capped) ? "step_preemptive" : "layer_chunk";
        cfg.cost_model_mode = "atlas_3d";
        cfg.gpu_queue_mode = "memory_slack";
        cfg.gpu_queue_max_aging_ms = 45000.0;
        cfg.gpu_queue_max_bypasses = 5;
        cfg.kv_eviction_mode = (policy_name == "morphserve_kv_recompute") ? "recompute" : "swap";
        cfg.super_pool_mib = (fam == "internvl_u") ? (is_ivlu_capped ? 4864 : 2560) : 14336;
        cfg.fine_kv_pool_mib = (fam == "internvl_u") ? (is_ivlu_capped ? 64 : 128) : 256;
        cfg.transient_va_gib = 16;
        cfg.kv_va_gib = (fam == "internvl_u") ? 8 : 16;
        cfg.allow_vmm_overflow = !(is_ivlu_capped || is_bagel_capped);
        if (policy_name == "no_m2_dual_path" || policy_name == "no_m2_dualpath") {
            cfg.routing_mode = "sticky_least_loaded";
            cfg.enable_work_stealing = false;
        } else if (policy_name == "no_m2_pacer_numa") {
            cfg.use_h2d_pacer = false;
            cfg.use_shared_numa_mirror = false;
        } else if (policy_name == "no_pacer_only") {
            cfg.use_h2d_pacer = false;
        } else if (policy_name == "no_numa_only") {
            cfg.use_shared_numa_mirror = false;
        } else if (policy_name == "no_substep_preempt") {
            cfg.preemption_mode = "step_preemptive_whole_turn";
        } else if (policy_name == "no_queue_sched") {
            cfg.gpu_queue_mode = "fcfs";
        }
    } else if (policy_name == "monolithic_dp" || policy_name == "monolithic_kv_swap") {
        set_non_morphserve_baseline_defaults(cfg, num_gpus, 1.0);
        cfg.use_idle_kv_swap = (policy_name == "monolithic_kv_swap");
    } else if (policy_name == "twostage_shm") {
        if (num_gpus < 2 || (num_gpus % 2) != 0) {
            throw std::invalid_argument("twostage_shm requires an even number of GPUs >= 2");
        }
        set_non_morphserve_baseline_defaults(cfg, num_gpus, 1.0);
        cfg.routing_mode = "twostage_shm";
        for (int g = 0; g < num_gpus; ++g) {
            ((g % 2 == 0) ? cfg.static_und_ranks : cfg.static_gen_ranks).push_back(g);
            cfg.initial_alphas[g] = ((g % 2) == 0) ? 0.0 : 1.0;
        }
    } else if (policy_name == "static_nccl_fission" || policy_name == "static_nccl_fission_kvswap" ||
               policy_name == "static_2und_6gen" || policy_name == "static_4und_4gen" ||
               policy_name == "static_6und_2gen" ||
               policy_name == "static_2u6g_kvswap" || policy_name == "static_4u4g_kvswap" ||
               policy_name == "static_6u2g_kvswap") {
        configure_static_fission_ranks(cfg, policy_name, num_gpus);
        cfg.use_idle_kv_swap = (policy_name == "static_nccl_fission_kvswap" ||
                                policy_name == "static_2u6g_kvswap" ||
                                policy_name == "static_4u4g_kvswap" ||
                                policy_name == "static_6u2g_kvswap");
    } else if (policy_name == "prism_tetriserve_coloc" || policy_name == "graceful_admission_coloc" ||
               policy_name == "prism_tetriserve_whole_turn" || policy_name == "prism_tetriserve_wt_guard" ||
               policy_name == "prism_tetriserve_wt_queue" || policy_name == "prism_tetriserve_cow") {
        set_non_morphserve_baseline_defaults(cfg, num_gpus, 1.0);
        cfg.use_tripool_vmm = true;
        cfg.kv_vmm_only = true;
        cfg.use_idle_kv_swap = true;
        const bool is_whole_turn =
            (policy_name == "prism_tetriserve_whole_turn" || policy_name == "prism_tetriserve_wt_guard" ||
             policy_name == "prism_tetriserve_wt_queue" || policy_name == "prism_tetriserve_cow");
        cfg.preemption_mode = is_whole_turn ? "step_preemptive_whole_turn" : "step_preemptive";
        cfg.enable_dit_slo_preempt_guard = (policy_name == "prism_tetriserve_wt_guard");
        if (policy_name == "prism_tetriserve_wt_queue") {
            cfg.gpu_queue_mode = "memory_slack";
        }
        if (policy_name == "prism_tetriserve_cow") {
            cfg.use_module3_cow_loopback = (fam != "internvl_u");
        }
        cfg.super_pool_mib = 0;
        cfg.fine_kv_pool_mib = 256;
        cfg.kv_va_gib = 16;
        cfg.allow_vmm_overflow = !is_bagel_capped;
        cfg.enable_graceful_admission_control = (policy_name == "graceful_admission_coloc");
    } else {
        set_non_morphserve_baseline_defaults(cfg, num_gpus, 0.0);
        cfg.use_naive_offload = true;
    }

    apply_policy_overrides(cfg, overrides);
    const bool has_ws_ov =
        has_ov && overrides.contains("enable_work_stealing") && !overrides["enable_work_stealing"].is_null();
    if (!has_ws_ov && cfg.routing_mode != "dual_path") {
        cfg.enable_work_stealing = false;
    }
    const bool has_spec_ov = has_ov && overrides.contains("enable_speculative_loopback") &&
                             !overrides["enable_speculative_loopback"].is_null();
    if (!has_spec_ov && !cfg.eff_use_gpu_loopback()) {
        cfg.enable_speculative_loopback = false;
    }
    return cfg;
}

std::vector<std::pair<std::string, PolicyConfig>> build_ablation_configs(
    int num_gpus,
    const nlohmann::json& overrides) {
    PolicyConfig full = PolicyConfig::from_preset("morphserve", num_gpus, overrides);
    auto make_variant = [&](const char* name, auto fn) {
        PolicyConfig c = full;
        c.policy_name = name;
        fn(c);
        return std::make_pair(std::string(name), std::move(c));
    };
    return {
        {"full_morphserve", full},
        make_variant("no_m1_tripool_vmm", [](PolicyConfig& c) { c.use_tripool_vmm = false; c.use_expert_pager = false; }),
        make_variant("no_m1_scoped_vae", [](PolicyConfig& c) { c.use_scoped_vae = false; }),
        make_variant("no_m2_dual_path", [](PolicyConfig& c) { c.routing_mode = "sticky_least_loaded"; c.enable_work_stealing = false; }),
        make_variant("no_m2_pacer_numa", [](PolicyConfig& c) { c.use_h2d_pacer = false; c.use_shared_numa_mirror = false; }),
        make_variant("no_m3_cow_loopback", [](PolicyConfig& c) { c.use_module3_cow_loopback = false; c.enable_speculative_loopback = false; }),
        make_variant("no_m4_layer_chunk", [](PolicyConfig& c) { c.preemption_mode = "non_preemptive"; }),
        make_variant("no_queue_sched", [](PolicyConfig& c) { c.gpu_queue_mode = "fcfs"; }),
        make_variant("no_work_stealing", [](PolicyConfig& c) { c.enable_work_stealing = false; }),
        make_variant("no_cow_only", [](PolicyConfig& c) { c.use_cow_cfg = false; c.use_gpu_loopback = true; }),
        make_variant("no_loopback_only", [](PolicyConfig& c) { c.use_cow_cfg = true; c.use_gpu_loopback = false; c.enable_speculative_loopback = false; }),
        make_variant("no_ar_coalesce", [](PolicyConfig& c) { c.max_ar_batch_size = 1; }),
        make_variant("no_substep_preempt", [](PolicyConfig& c) { c.preemption_mode = "step_preemptive_whole_turn"; }),
    };
}

std::vector<std::pair<std::string, PolicyConfig>> build_static_split_configs(
    int num_gpus,
    const nlohmann::json& overrides) {
    if (num_gpus < 4 || (num_gpus % 4) != 0) {
        throw std::invalid_argument(
            "build_static_split_configs requires num_gpus >= 4 and divisible by 4, got " +
            std::to_string(num_gpus));
    }
    return {
        {"morphserve_elastic", PolicyConfig::from_preset("morphserve", num_gpus, overrides)},
        {"static_2und_6gen", PolicyConfig::from_preset("static_2und_6gen", num_gpus, overrides)},
        {"static_4und_4gen", PolicyConfig::from_preset("static_4und_4gen", num_gpus, overrides)},
        {"static_6und_2gen", PolicyConfig::from_preset("static_6und_2gen", num_gpus, overrides)},
    };
}

}  // namespace morphserve::control
