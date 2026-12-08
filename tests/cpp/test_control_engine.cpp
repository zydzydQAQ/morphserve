#include "morphserve/control/budget_planner.hpp"
#include "morphserve/control/gpu_queue_scheduler.hpp"
#include "morphserve/control/hash_util.hpp"
#include "morphserve/control/morph_controller.hpp"
#include "morphserve/control/performance_atlas.hpp"
#include "morphserve/control/policy.hpp"
#include "morphserve/control/preempt_edf.hpp"
#include "morphserve/control/report_aggregator.hpp"
#include "morphserve/control/router.hpp"
#include "morphserve/control/topology.hpp"
#include "morphserve/runtime/h2d_pacer.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] " << file << ":" << line << ": " << expr << "\n";
    }
}

#define MS_CHECK(cond) check_impl(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

void test_hash_util_and_operator_profile() {
    using namespace morphserve::control;

    // Known NIST SHA-256 vectors.
    MS_CHECK(
        sha256_hex_bytes(nullptr, 0) ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const uint8_t abc[3] = {'a', 'b', 'c'};
    MS_CHECK(
        sha256_hex_bytes(abc, 3) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const uint32_t h1 = md5_prefix_u32("morphserve_session_0");
    const uint32_t h2 = md5_prefix_u32("morphserve_session_0");
    const uint32_t h3 = md5_prefix_u32("morphserve_session_1");
    MS_CHECK(h1 == h2);
    MS_CHECK(h1 != h3);

    const std::vector<double> vals = {10.0, 20.0, 30.0, 40.0};
    MS_CHECK(std::abs(percentile_raw(vals, 50.0) - 25.0) < 1e-9);
    MS_CHECK(std::abs(mean_raw(vals) - 25.0) < 1e-9);
    MS_CHECK(std::abs(percentile_rounded(vals, 95.0) - 38.5) < 1e-9);
    MS_CHECK(percentile_raw({}, 95.0) == 0.0);
    MS_CHECK(mean_raw({}) == 0.0);

    // FlashPrefix-CFG arithmetic-intensity gate.
    MS_CHECK(should_use_cascade_cfg_split(1024, 2048, 2));
    MS_CHECK(!should_use_cascade_cfg_split(1024, 1024, 2));
    MS_CHECK(!should_use_cascade_cfg_split(1024, 2048, 1));
    MS_CHECK(!should_use_cascade_cfg_split(4096, 8192, 2));
    MS_CHECK(should_use_cascade_cfg_split(4096, 16384, 2));

    // OperatorLatencyProfile JSON round-trip and BAGEL vs InternVL-U SLO thresholds.
    OperatorLatencyProfile op;
    op.ar_prefill_ms = 71.5;
    op.ar_tpot_ms = 58.25;
    op.prep_overhead_ms = 210.0;
    op.bagel_dit_512_step_ms = 260.0;
    op.bagel_dit_1024_step_ms = 980.0;
    op.bagel_expert_bytes = 11000LL * kMiB;
    op.internvlu_dit_1024_step_ms = 390.0;
    const OperatorLatencyProfile op_rt = OperatorLatencyProfile::from_json(op.to_json());
    MS_CHECK(std::abs(op_rt.ar_prefill_ms - 71.5) < 1e-9);
    MS_CHECK(std::abs(op_rt.ar_tpot_ms - 58.25) < 1e-9);
    MS_CHECK(std::abs(op_rt.prep_overhead_ms - 210.0) < 1e-9);
    MS_CHECK(std::abs(op_rt.bagel_dit_512_step_ms - 260.0) < 1e-9);
    MS_CHECK(std::abs(op_rt.bagel_dit_1024_step_ms - 980.0) < 1e-9);
    MS_CHECK(op_rt.bagel_expert_bytes == 11000LL * kMiB);
    MS_CHECK(std::abs(op_rt.internvlu_dit_1024_step_ms - 390.0) < 1e-9);

    const auto bagel_slo = default_operator_profile().slo_thresholds_ms(3.0, "bagel");
    const auto ivl_slo = default_operator_profile().slo_thresholds_ms(3.0, "internvl_u");
    MS_CHECK(std::abs(bagel_slo.at("ar_tpot_slo_ms") - 152.10) < 1e-6);
    MS_CHECK(std::abs(bagel_slo.at("dit_512_slo_ms") - 14916.30) < 1e-6);
    MS_CHECK(std::abs(bagel_slo.at("dit_1024_slo_ms") - 57219.60) < 1e-6);
    MS_CHECK(std::abs(default_operator_profile().unloaded_dit_turn_ms("bagel", 1024, 10) - 9675.16) < 1e-6);
    MS_CHECK(std::abs(ivl_slo.at("ar_tpot_slo_ms") - 132.0) < 1e-6);
    MS_CHECK(std::abs(ivl_slo.at("dit_512_slo_ms") - 7484.40) < 1e-6);
    MS_CHECK(std::abs(ivl_slo.at("dit_1024_slo_ms") - 21374.40) < 1e-6);

    // Modality-normalized AR TTFT thresholds (text-only vs 512^2 / 1024^2 image inputs).
    MS_CHECK(std::abs(default_operator_profile().ar_ttft_slo_for(false, 0, 512, 2.0, "bagel") - 250.0) < 1e-6);
    MS_CHECK(std::abs(default_operator_profile().ar_ttft_slo_for(true, 1, 512, 2.0, "bagel") - 2800.0) < 1e-6);
    MS_CHECK(default_operator_profile().ar_ttft_slo_for(true, 2, 512, 2.0, "bagel") >
             default_operator_profile().ar_ttft_slo_for(true, 1, 512, 2.0, "bagel"));
    MS_CHECK(default_operator_profile().ar_ttft_slo_for(true, 1, 1024, 2.0, "bagel") >
             default_operator_profile().ar_ttft_slo_for(true, 1, 512, 2.0, "bagel"));
}

void test_policy_presets_and_overrides() {
    using namespace morphserve::control;

    for (const char* p : kValidPolicies) {
        MS_CHECK(is_valid_policy_name(p));
    }
    for (const char* p : kStaticSplitPolicies) {
        MS_CHECK(is_valid_policy_name(p));
    }
    MS_CHECK(!is_valid_policy_name("unknown_policy_xyz"));

    // Asymmetric static-fission presets directly through PolicyConfig::from_preset.
    const PolicyConfig p26 = PolicyConfig::from_preset("static_2und_6gen", 8);
    MS_CHECK(p26.policy_name == "static_2und_6gen");
    MS_CHECK(p26.routing_mode == "static_nccl_fission");
    MS_CHECK(p26.static_und_ranks == (std::vector<int>{0, 4}));
    MS_CHECK(p26.static_gen_ranks == (std::vector<int>{1, 2, 3, 5, 6, 7}));
    MS_CHECK(p26.role_of(0) == "und" && p26.role_of(4) == "und");
    MS_CHECK(p26.role_of(1) == "gen" && p26.role_of(7) == "gen");
    MS_CHECK(std::abs(p26.initial_alphas.at(0) - 0.0) < 1e-9);
    MS_CHECK(std::abs(p26.initial_alphas.at(1) - 1.0) < 1e-9);

    const PolicyConfig p62 = PolicyConfig::from_preset("static_6und_2gen", 8);
    MS_CHECK(p62.policy_name == "static_6und_2gen");
    MS_CHECK(p62.routing_mode == "static_nccl_fission");
    MS_CHECK(p62.static_und_ranks == (std::vector<int>{0, 1, 2, 4, 5, 6}));
    MS_CHECK(p62.static_gen_ranks == (std::vector<int>{3, 7}));
    MS_CHECK(p62.role_of(2) == "und" && p62.role_of(3) == "gen");

    const PolicyConfig p44 = PolicyConfig::from_preset("static_4und_4gen", 8);
    MS_CHECK(p44.static_und_ranks == (std::vector<int>{0, 1, 4, 5}));
    MS_CHECK(p44.static_gen_ranks == (std::vector<int>{2, 3, 6, 7}));

    // `use_idle_kv_swap` policy contract & `monolithic_kv_swap` preset parity.
    const PolicyConfig p_ms = PolicyConfig::from_preset("morphserve", 8);
    const PolicyConfig p_mono = PolicyConfig::from_preset("monolithic_dp", 8);
    const PolicyConfig p_mono_swap = PolicyConfig::from_preset("monolithic_kv_swap", 8);
    const PolicyConfig p_prism = PolicyConfig::from_preset("prism_tetriserve_coloc", 8);
    const PolicyConfig p_shm = PolicyConfig::from_preset("twostage_shm", 8);
    const PolicyConfig p_naive = PolicyConfig::from_preset("naive_host_offload", 8);
    MS_CHECK(p_ms.use_idle_kv_swap == true);
    MS_CHECK(p_ms.cost_model_mode == "atlas_3d");
    MS_CHECK(p_ms.gpu_queue_mode == "memory_slack");
    MS_CHECK(p_ms.batch_invariant_decode == false);
    MS_CHECK(p_ms.enable_work_stealing == true);
    MS_CHECK(p_ms.enable_speculative_loopback == false);
    MS_CHECK(p_ms.enable_soft_role_affinity == false);
    MS_CHECK(std::abs(p_ms.gpu_queue_max_aging_ms - 45000.0) < 1e-9);
    MS_CHECK(p_ms.gpu_queue_max_bypasses == 5);
    const PolicyConfig p_ms_1g = PolicyConfig::from_preset("morphserve", 1);
    MS_CHECK(p_ms_1g.routing_mode == "sticky_least_loaded");
    MS_CHECK(p_ms_1g.enable_work_stealing == false);
    MS_CHECK(p_ms_1g.enable_speculative_loopback == false);
    MS_CHECK(p_ms_1g.enable_soft_role_affinity == false);
    MS_CHECK(p_mono.use_idle_kv_swap == false);
    MS_CHECK(p_mono.gpu_queue_mode == "fcfs");
    MS_CHECK(!p_mono.batch_invariant_decode && !p_mono.enable_work_stealing &&
             !p_mono.enable_speculative_loopback && !p_mono.enable_soft_role_affinity);
    MS_CHECK(p_mono_swap.use_idle_kv_swap == true);
    MS_CHECK(p_mono_swap.gpu_queue_mode == "fcfs");
    MS_CHECK(!p_mono_swap.enable_work_stealing && !p_mono_swap.enable_speculative_loopback &&
             !p_mono_swap.enable_soft_role_affinity);
    MS_CHECK(p_mono_swap.routing_mode == p_mono.routing_mode && !p_mono_swap.use_tripool_vmm && !p_mono_swap.use_scoped_vae);
    MS_CHECK(p_prism.use_idle_kv_swap == true);
    MS_CHECK(p_prism.gpu_queue_mode == "fcfs");
    MS_CHECK(!p_prism.batch_invariant_decode && !p_prism.enable_work_stealing &&
             !p_prism.enable_speculative_loopback && !p_prism.enable_soft_role_affinity);
    MS_CHECK(std::abs(p_prism.gpu_queue_max_aging_ms - 45000.0) < 1e-9);
    MS_CHECK(p_prism.gpu_queue_max_bypasses == 5);
    MS_CHECK(p_prism.super_pool_mib == 0 && p_prism.fine_kv_pool_mib == 256);
    MS_CHECK(p_shm.use_idle_kv_swap == false);
    MS_CHECK(p_shm.gpu_queue_mode == "fcfs");
    MS_CHECK(!p_shm.enable_work_stealing && !p_shm.enable_speculative_loopback && !p_shm.enable_soft_role_affinity);
    MS_CHECK(p_naive.use_idle_kv_swap == false);
    MS_CHECK(p_naive.gpu_queue_mode == "fcfs");
    MS_CHECK(!p_naive.enable_work_stealing && !p_naive.enable_speculative_loopback && !p_naive.enable_soft_role_affinity);
    MS_CHECK(p44.use_idle_kv_swap == false);
    MS_CHECK(p44.gpu_queue_mode == "fcfs");
    MS_CHECK(!p44.enable_work_stealing && !p44.enable_speculative_loopback && !p44.enable_soft_role_affinity);
    MS_CHECK(std::abs(p_ms.warmup_window_s - 60.0) < 1e-9);
    MS_CHECK(std::abs(p_ms.steady_window_s - 150.0) < 1e-9);
    MS_CHECK(std::abs(p_ms.cooldown_s - 30.0) < 1e-9);

    // InternVL-U Regime A enables M4 `layer_chunk` mid-step preemption (co-resident VLM+Decoder);
    // quota-capped Regime B uses `step_preemptive` (via M1 TriPool-VMM unpin-on-yield tail-layer handoff).
    const PolicyConfig p_ivlu_a = PolicyConfig::from_preset("morphserve", 8, {{"model_family", "internvl_u"}});
    const PolicyConfig p_ivlu_b_q = PolicyConfig::from_preset(
        "morphserve", 8, {{"model_family", "internvl_u"}, {"gpu_memory_quota_mib", 12288.0}});
    const PolicyConfig p_ivlu_b_f = PolicyConfig::from_preset(
        "morphserve", 8, {{"model_family", "internvl_u"}, {"gpu_memory_fraction", 0.30}});
    MS_CHECK(p_ivlu_a.preemption_mode == "layer_chunk");
    MS_CHECK(p_ivlu_a.cost_model_mode == "atlas_3d");
    MS_CHECK(p_ivlu_a.enable_work_stealing == true);
    MS_CHECK(p_ivlu_a.enable_speculative_loopback == false);
    MS_CHECK(p_ivlu_a.enable_soft_role_affinity == false);
    MS_CHECK(p_ivlu_a.allow_vmm_overflow == true);
    MS_CHECK(p_ivlu_a.super_pool_mib == 2560 && p_ivlu_a.fine_kv_pool_mib == 128);
    MS_CHECK(p_ivlu_b_q.preemption_mode == "step_preemptive");
    MS_CHECK(p_ivlu_b_q.allow_vmm_overflow == false);
    MS_CHECK(p_ivlu_b_f.preemption_mode == "step_preemptive");
    MS_CHECK(p_ivlu_b_f.allow_vmm_overflow == false);

    // Symmetric fair `prism_tetriserve_coloc` on InternVL-U: both Regime A and quota-capped Regime B
    // share the identical `step_preemptive` + `memory_slack` policy config as `morphserve` (runtime
    // mid-DiT preemption under 12 GiB quota then depends strictly on TriPool-VMM co-paging support).
    const PolicyConfig p_prism_ivlu_a = PolicyConfig::from_preset("prism_tetriserve_coloc", 8, {{"model_family", "internvl_u"}});
    const PolicyConfig p_prism_ivlu_b = PolicyConfig::from_preset(
        "prism_tetriserve_coloc", 8, {{"model_family", "internvl_u"}, {"gpu_memory_quota_mib", 12288.0}});
    MS_CHECK(p_prism_ivlu_a.preemption_mode == "step_preemptive");
    MS_CHECK(p_prism_ivlu_a.gpu_queue_mode == "fcfs");
    MS_CHECK(p_prism_ivlu_b.preemption_mode == "step_preemptive");
    MS_CHECK(p_prism_ivlu_b.gpu_queue_mode == "fcfs");

    // Live KV recompute, static-fission+KVSwap & graceful-admission variant presets are accepted without changing `kValidPolicies` size (7).
    MS_CHECK(kValidPolicies.size() == 7);
    MS_CHECK(is_valid_policy_name("morphserve_kv_recompute"));
    MS_CHECK(is_valid_policy_name("static_nccl_fission_kvswap"));
    MS_CHECK(is_valid_policy_name("graceful_admission_coloc"));
    const PolicyConfig p_recomp = PolicyConfig::from_preset("morphserve_kv_recompute", 8);
    MS_CHECK(p_recomp.policy_name == "morphserve_kv_recompute");
    MS_CHECK(p_recomp.routing_mode == "dual_path");
    MS_CHECK(p_recomp.cost_model_mode == "atlas_3d");
    MS_CHECK(p_recomp.use_idle_kv_swap == true);
    MS_CHECK(p_recomp.kv_eviction_mode == "recompute");
    MS_CHECK(p_recomp.enable_work_stealing == true);
    MS_CHECK(p_recomp.enable_speculative_loopback == false);
    MS_CHECK(p_recomp.enable_soft_role_affinity == false);
    MS_CHECK(p_recomp.enable_graceful_admission_control == false);
    MS_CHECK(p_recomp.max_ar_batch_size == 8);

    const PolicyConfig p_fiss_swap = PolicyConfig::from_preset("static_nccl_fission_kvswap", 8);
    MS_CHECK(p_fiss_swap.policy_name == "static_nccl_fission_kvswap");
    MS_CHECK(p_fiss_swap.routing_mode == "static_nccl_fission");
    MS_CHECK(p_fiss_swap.use_idle_kv_swap == true);
    MS_CHECK(p_fiss_swap.enable_graceful_admission_control == false);
    MS_CHECK(p_fiss_swap.static_und_ranks == (std::vector<int>{0, 1, 4, 5}));
    MS_CHECK(p_fiss_swap.static_gen_ranks == (std::vector<int>{2, 3, 6, 7}));

    const PolicyConfig p_graceful = PolicyConfig::from_preset(
        "graceful_admission_coloc", 8, {{"model_family", "internvl_u"}, {"gpu_memory_quota_mib", 12288.0}});
    MS_CHECK(p_graceful.policy_name == "graceful_admission_coloc");
    MS_CHECK(p_graceful.routing_mode == "sticky_least_loaded");
    MS_CHECK(p_graceful.use_tripool_vmm == true);
    MS_CHECK(p_graceful.kv_vmm_only == true);
    MS_CHECK(p_graceful.use_expert_pager == false);
    MS_CHECK(p_graceful.use_scoped_vae == false);
    MS_CHECK(p_graceful.use_idle_kv_swap == true);
    MS_CHECK(p_graceful.preemption_mode == "step_preemptive");
    MS_CHECK(p_graceful.enable_graceful_admission_control == true);
    MS_CHECK(p_prism.enable_graceful_admission_control == false);

    // Explicit BAGEL GPU memory quota disables VMM overflow cleanly for both MorphServe and Prism.
    const PolicyConfig p_bagel_q = PolicyConfig::from_preset(
        "morphserve", 8, {{"model_family", "bagel"}, {"gpu_memory_quota_mib", 32768.0}});
    const PolicyConfig p_prism_bagel_q = PolicyConfig::from_preset(
        "prism_tetriserve_coloc", 8, {{"model_family", "bagel"}, {"gpu_memory_quota_mib", 32768.0}});
    MS_CHECK(p_bagel_q.allow_vmm_overflow == false);
    MS_CHECK(p_prism_bagel_q.allow_vmm_overflow == false);

    // Full override coverage + JSON round-trip.
    const PolicyConfig custom = PolicyConfig::from_preset(
        "morphserve",
        8,
        {
            {"dit_slo_scale_k", 3.5},
            {"allow_cascade_cfg_split", true},
            {"use_idle_kv_swap", false},
            {"batch_invariant_decode", true},
            {"enable_work_stealing", false},
            {"enable_speculative_loopback", false},
            {"enable_soft_role_affinity", true},
            {"think_time_dist", "constant"},
            {"think_time_median_s", 11.5},
            {"think_time_sigma", 0.4},
            {"ar_tpot_slo_mode", "strict_max"},
            {"steady_window_mode", "session_trim"},
            {"warmup_window_s", 45.0},
            {"steady_window_s", 150.0},
            {"cooldown_s", 20.0},
            {"steady_state_trim_frac", 0.2},
            {"gpu_memory_quota_mib", 12288.0},
            {"max_ar_batch_size", 1},
        });
    const PolicyConfig rt = PolicyConfig::from_json(custom.to_json());
    MS_CHECK(std::abs(rt.dit_slo_scale_k - 3.5) < 1e-9);
    MS_CHECK(rt.allow_cascade_cfg_split == true);
    MS_CHECK(rt.use_idle_kv_swap == false);
    MS_CHECK(rt.batch_invariant_decode == true);
    MS_CHECK(rt.enable_work_stealing == false);
    MS_CHECK(rt.enable_speculative_loopback == false);
    MS_CHECK(rt.enable_soft_role_affinity == true);
    MS_CHECK(rt.use_module3_cow_loopback == true);  // Standalone `no_spec_loopback` keeps CoW loopback enabled.
    MS_CHECK(rt.routing_mode == "dual_path");       // Standalone `no_work_steal` keeps dual-path routing enabled.
    MS_CHECK(rt.think_time_dist == "constant");
    MS_CHECK(std::abs(rt.think_time_median_s - 11.5) < 1e-9);
    MS_CHECK(std::abs(rt.think_time_sigma - 0.4) < 1e-9);
    MS_CHECK(rt.ar_tpot_slo_mode == "strict_max");
    MS_CHECK(rt.steady_window_mode == "session_trim");
    MS_CHECK(std::abs(rt.warmup_window_s - 45.0) < 1e-9);
    MS_CHECK(std::abs(rt.steady_window_s - 150.0) < 1e-9);
    MS_CHECK(std::abs(rt.cooldown_s - 20.0) < 1e-9);
    MS_CHECK(std::abs(rt.steady_state_trim_frac - 0.2) < 1e-9);
    MS_CHECK(rt.gpu_memory_quota_mib.has_value() && std::abs(*rt.gpu_memory_quota_mib - 12288.0) < 1e-9);
    MS_CHECK(rt.max_ar_batch_size == 1);

    // Decoupled Leave-One-Out M1-M4 + Queue + Work-Stealing + Fine-Grained M3/Coalesce/SubStep ablations propagate overrides.
    const auto abl = build_ablation_configs(8, {{"dit_slo_scale_k", 3.5}});
    MS_CHECK(abl.size() == 13);
    MS_CHECK(abl[0].first == "full_morphserve" && abl[0].second.use_tripool_vmm && abl[0].second.preemption_mode == "layer_chunk" &&
             abl[0].second.cost_model_mode == "atlas_3d" && abl[0].second.enable_work_stealing &&
             !abl[0].second.enable_speculative_loopback && !abl[0].second.enable_soft_role_affinity);
    MS_CHECK(abl[1].first == "no_m1_tripool_vmm" && !abl[1].second.use_tripool_vmm && !abl[1].second.use_expert_pager &&
             abl[1].second.use_scoped_vae && abl[1].second.use_h2d_pacer && abl[1].second.use_shared_numa_mirror);
    MS_CHECK(abl[2].first == "no_m1_scoped_vae" && !abl[2].second.use_scoped_vae && abl[2].second.use_tripool_vmm &&
             abl[2].second.use_expert_pager);
    MS_CHECK(abl[3].first == "no_m2_dual_path" && abl[3].second.routing_mode == "sticky_least_loaded" &&
             !abl[3].second.enable_work_stealing && abl[3].second.use_h2d_pacer && abl[3].second.use_shared_numa_mirror);
    MS_CHECK(abl[4].first == "no_m2_pacer_numa" && !abl[4].second.use_h2d_pacer && !abl[4].second.use_shared_numa_mirror &&
             abl[4].second.routing_mode == "dual_path" && abl[4].second.enable_work_stealing);
    MS_CHECK(abl[5].first == "no_m3_cow_loopback" && !abl[5].second.use_module3_cow_loopback &&
             !abl[5].second.enable_speculative_loopback && abl[5].second.use_tripool_vmm);
    MS_CHECK(abl[6].first == "no_m4_layer_chunk" && abl[6].second.preemption_mode == "non_preemptive" &&
             abl[6].second.use_tripool_vmm);
    MS_CHECK(abl[7].first == "no_queue_sched" && abl[7].second.gpu_queue_mode == "fcfs" &&
             abl[7].second.use_tripool_vmm && abl[7].second.preemption_mode == "layer_chunk");
    MS_CHECK(abl[8].first == "no_work_stealing" && !abl[8].second.enable_work_stealing &&
             abl[8].second.routing_mode == "dual_path" && abl[8].second.use_tripool_vmm);
    MS_CHECK(abl[9].first == "no_cow_only" && !abl[9].second.eff_use_cow_cfg() && abl[9].second.eff_use_gpu_loopback());
    MS_CHECK(abl[10].first == "no_loopback_only" && abl[10].second.eff_use_cow_cfg() && !abl[10].second.eff_use_gpu_loopback());
    MS_CHECK(abl[11].first == "no_ar_coalesce" && abl[11].second.max_ar_batch_size == 1 && abl[11].second.preemption_mode == "layer_chunk");
    MS_CHECK(abl[12].first == "no_substep_preempt" && abl[12].second.preemption_mode == "step_preemptive_whole_turn" &&
             abl[12].second.use_tripool_vmm && abl[12].second.gpu_queue_mode == "memory_slack" &&
             !abl[12].second.enable_dit_slo_preempt_guard);
    for (const auto& [_, cfg] : abl) {
        MS_CHECK(std::abs(cfg.dit_slo_scale_k - 3.5) < 1e-9);
    }

    // Whole-turn Prism+TetriServe, +Guard, +Queue, +CoW, DiT-SLO guard default-OFF & explicit opt-in, fixed-split +KVSwap, and Pillar-2 presets.
    const PolicyConfig p_ms_default = PolicyConfig::from_preset("morphserve", 8);
    const PolicyConfig p_ms_guard_ov = PolicyConfig::from_preset("morphserve", 8, {{"enable_dit_slo_preempt_guard", true}});
    const PolicyConfig p_no_guard = PolicyConfig::from_preset("no_dit_slo_guard", 8);
    const PolicyConfig p_prism_orig = PolicyConfig::from_preset("prism_tetriserve_coloc", 8);
    const PolicyConfig p_prism_wt = PolicyConfig::from_preset("prism_tetriserve_whole_turn", 8);
    const PolicyConfig p_prism_wt_g = PolicyConfig::from_preset("prism_tetriserve_wt_guard", 8);
    const PolicyConfig p_prism_wt_q = PolicyConfig::from_preset("prism_tetriserve_wt_queue", 8);
    const PolicyConfig p_prism_cow = PolicyConfig::from_preset("prism_tetriserve_cow", 8);
    const PolicyConfig p_no_substep = PolicyConfig::from_preset("no_substep_preempt", 8);
    const PolicyConfig p_no_queue = PolicyConfig::from_preset("no_queue_sched", 8);
    MS_CHECK(!p_ms_default.enable_dit_slo_preempt_guard);
    MS_CHECK(p_ms_guard_ov.enable_dit_slo_preempt_guard);
    MS_CHECK(!p_no_guard.enable_dit_slo_preempt_guard && p_no_guard.preemption_mode == "layer_chunk" && p_no_guard.use_tripool_vmm);
    MS_CHECK(p_prism_orig.preemption_mode == "step_preemptive" && !p_prism_orig.use_module3_cow_loopback && !p_prism_orig.enable_dit_slo_preempt_guard);
    MS_CHECK(p_prism_wt.preemption_mode == "step_preemptive_whole_turn" && !p_prism_wt.use_module3_cow_loopback &&
             p_prism_wt.kv_vmm_only && p_prism_wt.use_idle_kv_swap && p_prism_wt.gpu_queue_mode == "fcfs" &&
             !p_prism_wt.enable_dit_slo_preempt_guard);
    MS_CHECK(p_prism_wt_g.preemption_mode == "step_preemptive_whole_turn" && !p_prism_wt_g.use_module3_cow_loopback &&
             p_prism_wt_g.kv_vmm_only && p_prism_wt_g.enable_dit_slo_preempt_guard);
    MS_CHECK(p_prism_wt_q.preemption_mode == "step_preemptive_whole_turn" && !p_prism_wt_q.use_module3_cow_loopback &&
             p_prism_wt_q.kv_vmm_only && p_prism_wt_q.use_idle_kv_swap && p_prism_wt_q.gpu_queue_mode == "memory_slack" &&
             !p_prism_wt_q.enable_dit_slo_preempt_guard);
    MS_CHECK(p_prism_cow.preemption_mode == "step_preemptive_whole_turn" && p_prism_cow.use_module3_cow_loopback &&
             p_prism_cow.kv_vmm_only && !p_prism_cow.enable_dit_slo_preempt_guard);
    MS_CHECK(p_no_substep.preemption_mode == "step_preemptive_whole_turn" && p_no_substep.use_tripool_vmm &&
             p_no_substep.use_expert_pager && p_no_substep.routing_mode == "dual_path" &&
             p_no_substep.gpu_queue_mode == "memory_slack" && !p_no_substep.enable_dit_slo_preempt_guard);
    MS_CHECK(p_no_queue.gpu_queue_mode == "fcfs" && p_no_queue.preemption_mode == "layer_chunk" &&
             p_no_queue.use_tripool_vmm && p_no_queue.routing_mode == "dual_path" &&
             !p_no_queue.enable_dit_slo_preempt_guard);
    MS_CHECK(PolicyConfig::from_json(p_no_guard.to_json()).enable_dit_slo_preempt_guard == false);
    MS_CHECK(PolicyConfig::from_json(p_prism_wt_g.to_json()).enable_dit_slo_preempt_guard == true);
    MS_CHECK(PolicyConfig::from_json(p_prism_wt_q.to_json()).gpu_queue_mode == "memory_slack");
    MS_CHECK(PolicyConfig::from_json(p_no_substep.to_json()).preemption_mode == "step_preemptive_whole_turn");
    MS_CHECK(PolicyConfig::from_json(p_no_queue.to_json()).gpu_queue_mode == "fcfs");

    const PolicyConfig p_2u6g_sw = PolicyConfig::from_preset("static_2u6g_kvswap", 8);
    const PolicyConfig p_4u4g_sw = PolicyConfig::from_preset("static_4u4g_kvswap", 8);
    const PolicyConfig p_6u2g_sw = PolicyConfig::from_preset("static_6u2g_kvswap", 8);
    MS_CHECK(p_2u6g_sw.routing_mode == "static_nccl_fission" && p_2u6g_sw.use_idle_kv_swap && p_2u6g_sw.static_und_ranks.size() == 2 && p_2u6g_sw.static_gen_ranks.size() == 6);
    MS_CHECK(p_4u4g_sw.routing_mode == "static_nccl_fission" && p_4u4g_sw.use_idle_kv_swap && p_4u4g_sw.static_und_ranks.size() == 4 && p_4u4g_sw.static_gen_ranks.size() == 4);
    MS_CHECK(p_6u2g_sw.routing_mode == "static_nccl_fission" && p_6u2g_sw.use_idle_kv_swap && p_6u2g_sw.static_und_ranks.size() == 6 && p_6u2g_sw.static_gen_ranks.size() == 2);

    // Pillar-2 selectable ablation presets & 35 GiB BAGEL quota override compatibility.
    const PolicyConfig p_no_dp = PolicyConfig::from_preset("no_m2_dual_path", 8);
    const PolicyConfig p_no_dp_alias = PolicyConfig::from_preset("no_m2_dualpath", 8);
    const PolicyConfig p_no_pn = PolicyConfig::from_preset("no_m2_pacer_numa", 8);
    const PolicyConfig p_no_p = PolicyConfig::from_preset("no_pacer_only", 8);
    const PolicyConfig p_no_n = PolicyConfig::from_preset("no_numa_only", 8);
    MS_CHECK(p_no_dp.routing_mode == "sticky_least_loaded" && !p_no_dp.enable_work_stealing && p_no_dp.use_h2d_pacer && p_no_dp.use_shared_numa_mirror);
    MS_CHECK(p_no_dp_alias.routing_mode == "sticky_least_loaded" && !p_no_dp_alias.enable_work_stealing && p_no_dp_alias.use_h2d_pacer && p_no_dp_alias.use_shared_numa_mirror);
    MS_CHECK(p_no_pn.routing_mode == "dual_path" && !p_no_pn.use_h2d_pacer && !p_no_pn.use_shared_numa_mirror);
    MS_CHECK(p_no_p.routing_mode == "dual_path" && !p_no_p.use_h2d_pacer && p_no_p.use_shared_numa_mirror);
    MS_CHECK(p_no_n.routing_mode == "dual_path" && p_no_n.use_h2d_pacer && !p_no_n.use_shared_numa_mirror);
    for (const char* q35_pol : {"no_dit_slo_guard", "no_m2_dual_path", "no_m2_dualpath", "no_m2_pacer_numa", "no_pacer_only", "no_numa_only", "no_substep_preempt", "no_queue_sched"}) {
        const auto q35 = WorkerBudgetPlanner::compute_bagel_quota_overrides(q35_pol, 8, 35.0);
        MS_CHECK(q35.at("overrides").at("super_pool_mib").get<int>() == 12544);
        MS_CHECK(q35.at("overrides").at("fine_kv_pool_mib").get<int>() == 1920);
        MS_CHECK(q35.at("overrides").at("allow_vmm_overflow").get<bool>() == false);
    }
    for (const char* q35_prism : {"prism_tetriserve_wt_guard", "prism_tetriserve_wt_queue"}) {
        const auto q35_wt = WorkerBudgetPlanner::compute_bagel_quota_overrides(q35_prism, 8, 35.0);
        MS_CHECK(q35_wt.at("overrides").at("super_pool_mib").get<int>() == 0);
        MS_CHECK(q35_wt.at("overrides").at("fine_kv_pool_mib").get<int>() == 2048);
        MS_CHECK(q35_wt.at("overrides").at("allow_vmm_overflow").get<bool>() == false);
    }

    const auto splits = build_static_split_configs(8, {{"dit_slo_scale_k", 2.5}});
    MS_CHECK(splits.size() == 4);
    MS_CHECK(splits[0].first == "morphserve_elastic" && splits[0].second.routing_mode == "dual_path");
    MS_CHECK(splits[1].first == "static_2und_6gen" && splits[1].second.static_und_ranks.size() == 2);
    MS_CHECK(splits[2].first == "static_4und_4gen" && splits[2].second.static_und_ranks.size() == 4);
    MS_CHECK(splits[3].first == "static_6und_2gen" && splits[3].second.static_und_ranks.size() == 6);
    for (const auto& [_, cfg] : splits) {
        MS_CHECK(std::abs(cfg.dit_slo_scale_k - 2.5) < 1e-9);
    }
}

void test_router_seams() {
    using namespace morphserve::control;

    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
    MS_CHECK(topo.same_half(0, 1));
    MS_CHECK(!topo.same_half(0, 4));

    // Custom OperatorLatencyProfile is honored by DualPathMorphRouter & crossover math.
    OperatorLatencyProfile custom_op;
    custom_op.bagel_expert_bytes = 6000LL * kMiB;
    custom_op.bagel_dit_512_step_ms = 200.0;
    auto pacer = std::make_shared<morphserve::runtime::HalfNodeH2DPacer>(topo.gpu_to_group_map(), 1);
    DualPathMorphRouter router(topo, pacer, custom_op);
    MS_CHECK(router.operator_profile().bagel_expert_bytes == 6000LL * kMiB);
    const double xover_custom = router.analytical_crossover_kv_mib(0.50, 0, 0.0, 0, 1);
    const double xover_default = DualPathMorphRouter(topo).analytical_crossover_kv_mib(0.50, 0, 0.0, 0, 1);
    MS_CHECK(xover_custom > 0.0 && xover_custom < xover_default);

    // Calling `plan_and_reserve_transition` reserves both pacer DMA slot and queue wait.
    router.init_workers(
        2,
        [](int) { return "hybrid"; },
        {{0, 0.0}, {1, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kMiB}});  // GPU 1 lacks free KV -> forces `in_place_morph` on GPU 0.

    CPTGRequestSpec req_morph;
    req_morph.req_id = "mut_morph";
    req_morph.src_gpu = 0;
    req_morph.architecture = "tight_mot";
    req_morph.kv_bytes = 400 * kMiB;
    req_morph.gen_expert_bytes = 6000LL * kMiB;
    req_morph.dit_step1_ms = 200.0;
    req_morph.dit_total_steps = 20;

    MS_CHECK(pacer->predicted_wait_ms(0, 0.0) == 0.0);
    const auto mut_morph = router.plan_and_reserve_transition("dual_path", {}, {}, req_morph, 5000.0, nullptr, {}, true, 0.0);
    MS_CHECK(mut_morph.first.path == "in_place_morph" && mut_morph.first.dst_gpu == 0 && mut_morph.second == "none");
    MS_CHECK(pacer->predicted_wait_ms(0, 0.0) > 0.0);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 5000.0) < 1e-6);
    router.release_dit_reservation(0, 5000.0);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 0.0) < 1e-6);

    // Explicit AR queue reservation seam.
    router.reserve_ar_queue(0, 145.5);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 145.5) < 1e-6);
    router.release_ar_queue(0, 45.5);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 100.0) < 1e-6);
    router.release_ar_queue(0, 500.0);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 0.0) < 1e-6);

    // `select_static_gen_gpu`, `route_batch`, and `state_ship` reservation checks.
    DualPathMorphRouter router_ship(topo);
    router_ship.init_workers(
        4,
        [](int g) { return (g == 1 || g == 3) ? "gen" : "hybrid"; },
        {{0, 0.5}, {1, 1.0}, {2, 0.5}, {3, 1.0}},
        {{0, 16 * kGiB}, {1, 600 * kMiB}, {2, 16 * kGiB}, {3, 16 * kGiB}});

    CPTGRequestSpec req_ship;
    req_ship.req_id = "r_ship";
    req_ship.src_gpu = 0;
    req_ship.architecture = "tight_mot";
    req_ship.kv_bytes = 400 * kMiB;
    req_ship.dit_step1_ms = 280.0;
    req_ship.dit_total_steps = 20;

    MS_CHECK(
        router_ship.select_static_gen_gpu("static_nccl_fission", {0, 2}, {1, 3}, 0, nullptr, {}, 256 * kMiB) == 1);

    // `twostage_shm` load-balances across ALL static_gen_ranks instead of hardcoded 2k -> 2k+1 pairing.
    router_ship.set_worker_state_fields(1, std::nullopt, 5000.0, std::nullopt, std::nullopt, std::nullopt);
    MS_CHECK(
        router_ship.select_static_gen_gpu("twostage_shm", {0, 2}, {1, 3}, 0, nullptr, {}, 256 * kMiB) == 3);
    router_ship.set_worker_state_fields(1, std::nullopt, 0.0, std::nullopt, std::nullopt, std::nullopt);

    const auto batch_decs = router_ship.route_batch({req_ship, req_ship}, router_ship.worker_states_snapshot(), 0.0);
    MS_CHECK(batch_decs.size() == 2);
    MS_CHECK(batch_decs[0].path == "state_ship" && batch_decs[0].dst_gpu == 1);
    MS_CHECK(batch_decs[1].path == "state_ship" && batch_decs[1].dst_gpu == 3);

    // Telemetry sequence monotonicity & inflight KV reconciliation on BOTH internal ledger and `ext_workers`.
    const auto mut_ship = router_ship.plan_and_reserve_transition("dual_path", {}, {}, req_ship, 50.0);
    MS_CHECK(mut_ship.first.dst_gpu == 1);
    MS_CHECK(router_ship.get_worker_state(1).kv_free_bytes == 200 * kMiB);
    router_ship.update_worker_telemetry(1, 1.0, 600 * kMiB, 5);
    MS_CHECK(router_ship.get_worker_state(1).kv_free_bytes == 200 * kMiB);
    router_ship.update_worker_telemetry(1, 0.25, 16 * kGiB, 4);  // Stale seq 4 < 5 ignored.
    MS_CHECK(router_ship.get_worker_state(1).kv_free_bytes == 200 * kMiB);
    MS_CHECK(std::abs(router_ship.get_worker_state(1).expert_alpha - 1.0) < 1e-9);

    DualPathMorphRouter router_ext(topo);
    std::map<int, WorkerState> ext_map = router_ext.init_workers(
        2,
        [](int g) { return (g == 1) ? "gen" : "hybrid"; },
        {{0, 0.5}, {1, 1.0}},
        {{0, 16 * kGiB}, {1, 600 * kMiB}});
    router_ext.reserve_kv_bytes(1, 400 * kMiB, &ext_map);
    MS_CHECK(ext_map.at(1).kv_free_bytes == 200 * kMiB);
    router_ext.update_worker_telemetry(1, 1.0, 600 * kMiB, 5, &ext_map);
    MS_CHECK(ext_map.at(1).kv_free_bytes == 200 * kMiB);
    router_ext.update_worker_telemetry(1, 0.25, 16 * kGiB, 4, &ext_map);  // Stale seq ignored on ext_map too.
    MS_CHECK(ext_map.at(1).kv_free_bytes == 200 * kMiB);
    MS_CHECK(std::abs(ext_map.at(1).expert_alpha - 1.0) < 1e-9);
    router_ext.release_kv_reservation(1, 400 * kMiB, 250 * kMiB, 6, &ext_map);
    MS_CHECK(ext_map.at(1).kv_free_bytes == 250 * kMiB);
    router_ext.release_kv_reservation(1, 0, 900 * kMiB, 5, &ext_map);  // Stale seq ignored on release too.
    MS_CHECK(ext_map.at(1).kv_free_bytes == 250 * kMiB);

    // Inter-node state-ship size cap & cross-node penalty.
    const auto topo_2node = ClusterTopologyProfile::from_multinode_measurements(
        2, 1, 10.0, 9.0, 2.0, 8.75, 10.35, "A100", 3.0, 12.0);
    MS_CHECK(topo_2node.fabric_tier(0, 1) == "inter_node");
    DualPathMorphRouter router_xnode(
        topo_2node, nullptr, default_operator_profile(), std::nullopt, 12.0, 0.90, true, true, 128LL * kMiB);
    router_xnode.init_workers(
        2,
        [](int g) { return (g == 1) ? "gen" : "hybrid"; },
        {{0, 0.0}, {1, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}});

    CPTGRequestSpec small_xnode = req_ship;
    small_xnode.kv_bytes = 64 * kMiB;  // <= 128 MiB cap -> allowed across inter_node fabric.
    const auto dec_small = router_xnode.decide(small_xnode);
    MS_CHECK(dec_small.path == "state_ship" && dec_small.dst_gpu == 1 && dec_small.hop_tier == "inter_node");
    MS_CHECK(dec_small.t_ship_ms > 12.0);

    CPTGRequestSpec large_xnode = req_ship;
    large_xnode.kv_bytes = 256 * kMiB;  // > 128 MiB cap -> blocked, must morph in place.
    const auto ship_large = router_xnode.evaluate_path_a_ship_ms(
        large_xnode, router_xnode.get_worker_state(0), router_xnode.get_worker_state(1), 0.0);
    MS_CHECK(std::isinf(ship_large.first));
    const auto dec_large = router_xnode.decide(large_xnode);
    MS_CHECK(dec_large.path == "in_place_morph" && dec_large.dst_gpu == 0);

    // Architecture-aware initial placement (`bridge_mllm_dit` vs `tight_mot`, `ar_only` non-DiT preference).
    DualPathMorphRouter router_arch(topo);
    router_arch.init_workers(2, [](int) { return "hybrid"; }, {{0, 0.0}, {1, 1.0}}, {{0, 16 * kGiB}, {1, 16 * kGiB}});
    MS_CHECK(
        router_arch.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "dit_t2i", nullptr, {{0, false}, {1, false}}, {}, {}, 2, "bridge_mllm_dit") ==
        0);
    MS_CHECK(
        router_arch.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "dit_t2i", nullptr, {{0, false}, {1, false}}, {}, {}, 2, "tight_mot") ==
        1);
    MS_CHECK(
        router_arch.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr, {{0, true}, {1, true}}, {{0, 1}, {1, 0}}, {{0, 0}, {1, 0}}, 6, "tight_mot") ==
        1);

    // Low-load tight_mot ar_only, dit_t2i, and cot_then_dit MUST spread uniformly across idle GPUs
    // despite minor post-VAE alpha dips (0.75 vs 1.0) so new sessions never pile onto 1-2 GPUs.
    DualPathMorphRouter router_spread(topo);
    router_spread.init_workers(
        4,
        [](int) { return "hybrid"; },
        {{0, 0.75}, {1, 1.0}, {2, 1.0}, {3, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}, {3, 16 * kGiB}});
    std::map<int, bool> all_idle = {{0, false}, {1, false}, {2, false}, {3, false}};
    std::set<int> picked_idle;
    for (int i = 0; i < 4; ++i) {
        picked_idle.insert(
            router_spread.select_initial_gpu(4, "dual_path", "layer_chunk", {}, "ar_only", nullptr, all_idle, {}, {}, 6, "tight_mot"));
    }
    MS_CHECK(picked_idle.size() == 4);
    std::set<int> picked_dit;
    for (int i = 0; i < 4; ++i) {
        picked_dit.insert(
            router_spread.select_initial_gpu(4, "dual_path", "layer_chunk", {}, "dit_t2i", nullptr, all_idle, {}, {}, 6, "tight_mot"));
    }
    MS_CHECK(picked_dit.size() == 4);
    std::set<int> picked_cot;
    for (int i = 0; i < 4; ++i) {
        picked_cot.insert(
            router_spread.select_initial_gpu(4, "dual_path", "layer_chunk", {}, "cot_then_dit", nullptr, all_idle, {}, {}, 6, "tight_mot"));
    }
    MS_CHECK(picked_cot.size() == 4);

    // Genuinely KV-heavy GPU (alpha <= 0.50) IS still preferred for ar_only, and bridge_mllm_dit prefers VLM-hot (<= 0.01).
    DualPathMorphRouter router_ivlu(topo);
    router_ivlu.init_workers(
        4,
        [](int) { return "hybrid"; },
        {{0, 0.0}, {1, 0.25}, {2, 0.0}, {3, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}, {3, 16 * kGiB}});
    const int iv_a = router_ivlu.select_initial_gpu(4, "dual_path", "non_preemptive", {}, "ar_only", nullptr, all_idle, {}, {}, 4, "bridge_mllm_dit");
    const int iv_b = router_ivlu.select_initial_gpu(4, "dual_path", "non_preemptive", {}, "ar_only", nullptr, all_idle, {}, {}, 4, "bridge_mllm_dit");
    // Post-VAE Decoder-hot rank 1 (alpha=0.25) MUST NOT be misclassified as VLM-hot (tier 0).
    MS_CHECK((iv_a == 0 && iv_b == 2) || (iv_a == 2 && iv_b == 0));

    // For bridge_mllm_dit dit_t2i, VLM-hot ranks (0, 2) are preferred over Decoder-hot ranks (1, 3)
    // while VLM queue wait <= 1200 ms, and elastically spill over when VLM ranks backlog > 1200 ms.
    router_ivlu.set_worker_state_fields(0, 0.0, 500.0, 0, 16 * kGiB, 1);
    router_ivlu.set_worker_state_fields(2, 0.0, 800.0, 0, 16 * kGiB, 1);
    router_ivlu.set_worker_state_fields(1, 0.25, 0.0, 0, 16 * kGiB, 1);
    router_ivlu.set_worker_state_fields(3, 1.0, 0.0, 0, 16 * kGiB, 1);
    const int iv_dit_warm = router_ivlu.select_initial_gpu(
        4, "dual_path", "non_preemptive", {}, "dit_t2i", nullptr, all_idle, {}, {}, 4, "bridge_mllm_dit");
    MS_CHECK(iv_dit_warm == 0);
    router_ivlu.set_worker_state_fields(0, 0.0, 2000.0, 0, 16 * kGiB, 1);
    router_ivlu.set_worker_state_fields(2, 0.0, 2000.0, 0, 16 * kGiB, 1);
    const int iv_dit_spill = router_ivlu.select_initial_gpu(
        4, "dual_path", "non_preemptive", {}, "dit_t2i", nullptr, all_idle, {}, {}, 4, "bridge_mllm_dit");
    MS_CHECK(iv_dit_spill == 1 || iv_dit_spill == 3);

    // reserve_ar_queue must NOT falsely inflate colocated_ar_b; set_colocated_ar_count controls it explicitly.
    router_ivlu.reserve_ar_queue(0, 100.0);
    MS_CHECK(router_ivlu.get_worker_state(0).colocated_ar_b == 0);
    router_ivlu.release_ar_queue(0, 100.0);
    router_ivlu.set_colocated_ar_count(0, 3);
    MS_CHECK(router_ivlu.get_worker_state(0).colocated_ar_b == 3);
    router_ivlu.set_colocated_ar_count(0, 0);
    MS_CHECK(router_ivlu.get_worker_state(0).colocated_ar_b == 0);

    // Warm src_hold_credit_ms prevents busy-to-busy double-queuing hops while still offloading to idle peers.
    DualPathMorphRouter router_hold(topo);
    router_hold.init_workers(
        2,
        [](int) { return "hybrid"; },
        {{0, 1.0}, {1, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}});
    router_hold.set_worker_state_fields(0, 1.0, 10000.0, 0, 16 * kGiB, 1);
    router_hold.set_worker_state_fields(1, 1.0, 8000.0, 0, 16 * kGiB, 1);
    CPTGRequestSpec req_hold;
    req_hold.req_id = "hold_busy";
    req_hold.src_gpu = 0;
    req_hold.architecture = "bridge_mllm_dit";
    req_hold.bridge_bytes = 4 * kMiB;
    req_hold.src_hold_credit_ms = 5000.0;
    const RouteDecision dec_busy = router_hold.decide(req_hold);
    MS_CHECK(dec_busy.path == "in_place_morph" && dec_busy.dst_gpu == 0);
    // When peer 1 is idle, still offload to peer 1 despite holding src lock!
    router_hold.set_worker_state_fields(1, 1.0, 0.0, 0, 16 * kGiB, 1);
    const RouteDecision dec_idle = router_hold.decide(req_hold);
    MS_CHECK(dec_idle.path == "state_ship" && dec_idle.dst_gpu == 1);
    // src_hold_credit_ms MUST also apply when src has partial post-VAE alpha < 1.0 so holding
    // src's lock never causes spurious Path-A hops onto busy peers.
    router_hold.set_worker_state_fields(0, 0.75, 10000.0, 0, 16 * kGiB, 1);
    router_hold.set_worker_state_fields(1, 1.0, 8000.0, 0, 16 * kGiB, 1);
    CPTGRequestSpec req_hold_partial = req_hold;
    req_hold_partial.architecture = "tight_mot";
    req_hold_partial.kv_bytes = 512 * kMiB;
    req_hold_partial.src_hold_credit_ms = 5000.0;
    const RouteDecision dec_busy_partial = router_hold.decide(req_hold_partial);
    MS_CHECK(dec_busy_partial.path == "in_place_morph" && dec_busy_partial.dst_gpu == 0);

    // Co-paged bridge_mllm_dit Regime B: VLM-hot src (alpha=0.0, post_evict=false) MUST NOT
    // appear cheaper to morph than a post-VAE Decoder-hot peer (alpha=0.40, post_evict=true).
    DualPathMorphRouter router_regb(topo);
    router_regb.init_workers(
        2,
        [](int) { return "hybrid"; },
        {{0, 0.0}, {1, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}});
    router_regb.update_worker_telemetry(1, 0.40, 16 * kGiB, 1);  // Triggers post_evict=true on Decoder-hot rank 1
    CPTGRequestSpec req_regb;
    req_regb.req_id = "ivlu_regb_ship_to_warm_dec";
    req_regb.src_gpu = 0;
    req_regb.architecture = "bridge_mllm_dit";
    req_regb.model_family = "internvl_u";
    req_regb.bridge_bytes = 4 * kMiB;
    req_regb.gen_expert_bytes = 5600LL * kMiB;
    req_regb.dit_step1_ms = 350.0;
    req_regb.dit_total_steps = 16;
    const RouteDecision dec_regb = router_regb.decide(req_regb);
    MS_CHECK(dec_regb.path == "state_ship" && dec_regb.dst_gpu == 1);
    MS_CHECK(dec_regb.t_ship_ms < dec_regb.t_morph_ms);

    // Zero-wait held-lock guard (`src_lock_held=true`): even when src has 45s backlog behind us
    // and peer 1 has 30s backlog, NEVER discard the 0 ms held lock to queue behind peer 1;
    // yet when peer 1 is truly idle (<= 1 ms), still offload to increase cluster parallelism!
    router_hold.set_worker_state_fields(0, 1.0, 45000.0, 0, 16 * kGiB, 1);
    router_hold.set_worker_state_fields(1, 1.0, 30000.0, 0, 16 * kGiB, 1);
    CPTGRequestSpec req_lock_held = req_hold;
    req_lock_held.src_lock_held = true;
    const RouteDecision dec_lh_busy = router_hold.decide(req_lock_held);
    MS_CHECK(dec_lh_busy.path == "in_place_morph" && dec_lh_busy.dst_gpu == 0);
    router_hold.set_worker_state_fields(1, 1.0, 0.0, 0, 16 * kGiB, 1);
    const RouteDecision dec_lh_idle = router_hold.decide(req_lock_held);
    MS_CHECK(dec_lh_idle.path == "state_ship" && dec_lh_idle.dst_gpu == 1);
    // When src has NO real backlog behind the held lock (<= 500 ms), stay in-place instead of wasting a ship.
    router_hold.set_worker_state_fields(0, 1.0, 120.0, 0, 16 * kGiB, 1);
    const RouteDecision dec_lh_uncontended = router_hold.decide(req_lock_held);
    MS_CHECK(dec_lh_uncontended.path == "in_place_morph" && dec_lh_uncontended.dst_gpu == 0);

    // SLO-feasible queue-aware routing & SLO-critical DiT preemption avoidance:
    // GPU 0 has 60s total backlog (expired) but 1s feasible wait; GPU 1 has 20s total & 15s feasible wait.
    // Dual-path transition & initial placement MUST pick GPU 0, and preempting AR MUST target
    // non-SLO-critical DiT GPU 1 before SLO-critical GPU 0.
    router_hold.set_worker_state_fields(0, 1.0, 60000.0, 0, 16 * kGiB, 1);
    router_hold.set_worker_state_fields(1, 1.0, 20000.0, 0, 16 * kGiB, 1);
    const std::map<int, double> feas_q = {{0, 1000.0}, {1, 15000.0}};
    const std::map<int, bool> both_busy = {{0, true}, {1, true}};
    const int init_feas = router_hold.select_initial_gpu(
        2, "dual_path", "non_preemptive", {}, "dit_t2i", nullptr, both_busy, {}, {}, 4, "bridge_mllm_dit", feas_q, {});
    MS_CHECK(init_feas == 0);
    const std::map<int, int> both_dit = {{0, 1}, {1, 1}};
    const std::map<int, int> crit_gpu0 = {{0, 1}, {1, 0}};
    const int pre_avoid_crit = router_hold.select_initial_gpu(
        2, "dual_path", "step_preemptive", {}, "ar_only", nullptr, both_busy, both_dit, {{0, 0}, {1, 0}}, 4,
        "bridge_mllm_dit", feas_q, crit_gpu0);
    MS_CHECK(pre_avoid_crit == 1);

    // Even when non-critical GPU 1 already has 1 active preemptor, protect SLO-critical DiT on GPU 0!
    const int pre_protect_crit = router_hold.select_initial_gpu(
        2, "dual_path", "step_preemptive", {}, "ar_only", nullptr, both_busy, both_dit, {{0, 0}, {1, 1}}, 4,
        "bridge_mllm_dit", feas_q, crit_gpu0);
    MS_CHECK(pre_protect_crit == 1);

    // Non-DiT AR pile-up guard: GPU 0 has `dit_cnt=0, pre_cnt=0` but 8000ms standalone AR backlog;
    // GPU 1 has `dit_cnt=1, pre_cnt=0, dit_crit=0`. Arriving `ar_only` MUST spill to GPU 1 instead of
    // piling infinitely onto GPU 0!
    router_hold.set_worker_state_fields(0, 0.0, 8000.0, 0, 16 * kGiB, 1);
    router_hold.set_worker_state_fields(1, 1.0, 4000.0, 0, 16 * kGiB, 1);
    const int pre_avoid_ar_pileup = router_hold.select_initial_gpu(
        2, "dual_path", "step_preemptive", {}, "ar_only", nullptr, both_busy, {{0, 0}, {1, 1}}, {{0, 0}, {1, 0}}, 4,
        "bridge_mllm_dit", feas_q, {{0, 0}, {1, 0}});
    MS_CHECK(pre_avoid_ar_pileup == 1);
}

void test_preempt_edf_controller() {
    using namespace morphserve::control;

    PreemptEdfController edf(28, 60.0, 4.0, 8.5, 20.0, 3);
    MS_CHECK(edf.compute_adaptive_chunk_layers(60.0) == 4);
    MS_CHECK(edf.compute_adaptive_chunk_layers(100.0) == 8);

    // Yield decision near vs far from deadline.
    MS_CHECK(edf.should_yield_now(10.00, 10.03, 10.0));   // -30 + 10 + 20 + 4 = +4 >= 0
    MS_CHECK(!edf.should_yield_now(10.00, 10.20, 10.0));  // -200 + 10 + 20 + 4 < 0

    // Microbatch selection with `force_all_urgent = false` vs `true`.
    const double dls[4] = {100.032, 100.015, 100.500, 100.025};
    std::vector<size_t> due;
    std::vector<size_t> deferred;
    edf.select_edf_microbatch(100.00, dls, 4, /*force_all_urgent=*/false, due, deferred);
    MS_CHECK(due == (std::vector<size_t>{1, 3, 0}));
    MS_CHECK(deferred == (std::vector<size_t>{2}));

    edf.select_edf_microbatch(100.00, dls, 4, /*force_all_urgent=*/true, due, deferred);
    MS_CHECK(due == (std::vector<size_t>{1, 3, 0, 2}));
    MS_CHECK(deferred.empty());

    // Eq. (4) non-vacuous coalescing window w_coal(B, k) = t_ar(B) + k_eff * t_lay + guard_ms < D_ar:
    // 1) Eager BAGEL 512^2 (D_ar=101.4, t_ar(1)=50.7, t_ar(2)=54.2, t_lay=10.5, guard=12.0 -> k=3, w_coal=97.7 < 101.4)
    PreemptEdfController edf_eager(28, 101.4, 12.0, 10.5, 50.7, 4);
    MS_CHECK(edf_eager.compute_adaptive_chunk_layers(-1.0, 2) == 3);
    MS_CHECK(std::abs(edf_eager.coalesce_window_ms(2) - 97.7) < 1e-6);
    MS_CHECK(edf_eager.coalesce_window_ms(2) < 101.4);
    // 2) CUDA-Graph 512^2 (D_ar=28.62, t_ar(2)=14.98, t_lay=10.28, guard=2.0 -> k=1, w_coal=27.26 < 28.62)
    PreemptEdfController edf_cg(28, 28.62, 2.0, 10.28, 14.31, 4);
    edf_cg.set_ema_ar_per_extra_ms(0.67);
    MS_CHECK(edf_cg.compute_adaptive_chunk_layers(-1.0, 2) == 1);
    MS_CHECK(std::abs(edf_cg.coalesce_window_ms(2) - 27.26) < 1e-6);
    MS_CHECK(edf_cg.coalesce_window_ms(2) < 28.62);

    // Eq. (4) non-vacuity with BAGEL R2 P95 jitter margin (D_ar=101.4, guard=18.0, t_lay=10.5):
    // 1) At floor t_ar(1)=45.0 -> t_ar(2)=48.5 -> k(1)=3 (no k=4 overshoot), k(2)=3, w_coal(2)=98.0 < 101.4.
    PreemptEdfController edf_r2_floor(28, 101.4, 18.0, 10.5, 45.0, 4);
    MS_CHECK(edf_r2_floor.compute_adaptive_chunk_layers(-1.0, 1) == 3);
    MS_CHECK(edf_r2_floor.compute_adaptive_chunk_layers(-1.0, 2) == 3);
    MS_CHECK(std::abs(edf_r2_floor.coalesce_window_ms(2) - 98.0) < 1e-6);
    MS_CHECK(edf_r2_floor.coalesce_window_ms(2) < 101.4);
    // 2) At calibrated t_ar(1)=50.7 -> t_ar(2)=54.2 -> k(2)=2, w_coal(2)=93.2 < 101.4.
    PreemptEdfController edf_r2_cal(28, 101.4, 18.0, 10.5, 50.7, 4);
    MS_CHECK(edf_r2_cal.compute_adaptive_chunk_layers(-1.0, 2) == 2);
    MS_CHECK(std::abs(edf_r2_cal.coalesce_window_ms(2) - 93.2) < 1e-6);
    MS_CHECK(edf_r2_cal.coalesce_window_ms(2) < 101.4);

    // Anti-phase lock prevention at 100 ms TPOT SLO (50 ms AR step -> w_coal(2)=99.0 ms < 100.0 ms):
    // 85 ms slack peer coalesces into B=2, while >w_coal peers (110 ms, 500 ms) are deferred.
    PreemptEdfController edf_bagel(28, 100.0, 14.0, 10.5, 50.0, 4);
    const double dls_anti[4] = {100.040, 100.085, 100.110, 100.500};
    edf_bagel.select_edf_microbatch(100.00, dls_anti, 4, /*force_all_urgent=*/false, due, deferred);
    MS_CHECK(due == (std::vector<size_t>{0, 1}));
    MS_CHECK(deferred == (std::vector<size_t>{2, 3}));

    // EMA updates.
    const double new_layer = edf_bagel.record_layer_sample(20.5);
    const double new_ar = edf_bagel.record_ar_batch_sample(70.0);
    MS_CHECK(std::abs(new_layer - 13.5) < 1e-9);
    MS_CHECK(std::abs(new_ar - 60.0) < 1e-9);
    MS_CHECK(std::abs(edf_bagel.ema_layer_ms() - 13.5) < 1e-9);
    MS_CHECK(std::abs(edf_bagel.ema_ar_step_ms() - 60.0) < 1e-9);
}

void test_worker_budget_planner() {
    using namespace morphserve::control;

    // Unconstrained 40 GiB Regime A plan (explicit large policy_super_pool_mib vs tight default 2560 MiB without +5632 MiB bloat).
    const auto unconstrained = WorkerBudgetPlanner::compute_internvlu_memory_plan(
        40960.0, 34000.0, 260.0, 4864LL * kMiB, 12288, 512, 64, true, std::nullopt, std::nullopt);
    MS_CHECK(!unconstrained.at("quota_constrained").get<bool>());
    MS_CHECK(unconstrained.at("allow_overflow").get<bool>());
    MS_CHECK(unconstrained.at("vmm_physical_pool_mib").get<int>() > 6688);

    const auto regime_a_tight = WorkerBudgetPlanner::compute_internvlu_memory_plan(
        40960.0, 26000.0, 12000.0, 2496LL * kMiB, 2560, 128, 64, true, std::nullopt, std::nullopt);
    MS_CHECK(!regime_a_tight.at("quota_constrained").get<bool>());
    MS_CHECK(regime_a_tight.at("vmm_physical_pool_mib").get<int>() <= 2816);

    // 12 GiB Regime B quota plan & verification using canonical `peak_pytorch_reserved_mib` + `vmm_physical_pool_mib`
    // with symmetric CUDA/NCCL driver reserve across MorphServe and ALL baselines.
    MS_CHECK(std::abs(WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(1, false) - 1152.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(1, true) - 1216.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(8, false) - 1344.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(8, true) - 1408.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(16, false) - 1600.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(16, true) - 1664.0) < 1e-9);

    const auto q_pair = WorkerBudgetPlanner::compute_internvlu_quota_overrides(
        "morphserve", 8, "/shared/data/MORPHSERVE/models/InternVL-U", 12.0, 40.0);
    MS_CHECK(std::abs(q_pair.second.at("cuda_nccl_reserve_mib").get<double>() - 1408.0) < 1e-6);
    MS_CHECK(std::abs(q_pair.second.at("runtime_pytorch_budget_mib").get<double>() - 4192.0) < 1e-6);
    MS_CHECK(std::abs(q_pair.second.at("runtime_combined_budget_mib").get<double>() - 10880.0) < 1e-6);
    MS_CHECK(std::abs(q_pair.second.at("runtime_total_nvml_budget_mib").get<double>() - 12288.0) < 1e-6);
    MS_CHECK(std::abs(q_pair.first.at("gpu_memory_fraction").get<double>() - 0.265625) < 1e-6);

    const auto q_ms_1g = WorkerBudgetPlanner::compute_internvlu_quota_overrides(
        "morphserve", 1, "/shared/data/MORPHSERVE/models/InternVL-U", 12.0, 40.0);
    MS_CHECK(std::abs(q_ms_1g.second.at("cuda_nccl_reserve_mib").get<double>() - 1216.0) < 1e-6);
    MS_CHECK(std::abs(q_ms_1g.second.at("runtime_pytorch_budget_mib").get<double>() - 4384.0) < 1e-6);
    MS_CHECK(std::abs(q_ms_1g.second.at("runtime_combined_budget_mib").get<double>() - 11072.0) < 1e-6);

    for (const char* base_pol : {"monolithic_dp", "prism_tetriserve_coloc", "naive_host_offload", "static_nccl_fission"}) {
        const auto qb8 = WorkerBudgetPlanner::compute_internvlu_quota_overrides(
            base_pol, 8, "/shared/data/MORPHSERVE/models/InternVL-U", 12.0, 40.0);
        MS_CHECK(std::abs(qb8.second.at("cuda_nccl_reserve_mib").get<double>() - 1344.0) < 1e-6);
        MS_CHECK(std::abs(qb8.second.at("vmm_physical_pool_mib").get<double>() - 0.0) < 1e-6);
        MS_CHECK(std::abs(qb8.second.at("runtime_pytorch_budget_mib").get<double>() - 10944.0) < 1e-6);
        MS_CHECK(std::abs(qb8.second.at("runtime_combined_budget_mib").get<double>() - 10944.0) < 1e-6);
        MS_CHECK(std::abs(qb8.second.at("runtime_total_nvml_budget_mib").get<double>() - 12288.0) < 1e-6);
        MS_CHECK(std::abs(qb8.first.at("gpu_memory_fraction").get<double>() - 0.267188) < 1e-6);
        const PolicyConfig pol_base = PolicyConfig::from_preset(base_pol, 8, qb8.first);
        const auto v_base_ok = WorkerBudgetPlanner::verify_internvlu_memory_quota(
            {{"peak_pytorch_reserved_mib", 10800.0}, {"peak_nvml_used_mib", 12144.0}}, pol_base, 12.0);
        MS_CHECK(v_base_ok.at("within_quota").get<bool>());
        MS_CHECK(std::abs(v_base_ok.at("vmm_physical_pool_mib").get<double>() - 0.0) < 1e-6);
    }
    const auto qb1 = WorkerBudgetPlanner::compute_internvlu_quota_overrides(
        "monolithic_dp", 1, "/shared/data/MORPHSERVE/models/InternVL-U", 12.0, 40.0);
    MS_CHECK(std::abs(qb1.second.at("cuda_nccl_reserve_mib").get<double>() - 1152.0) < 1e-6);
    MS_CHECK(std::abs(qb1.second.at("runtime_pytorch_budget_mib").get<double>() - 11136.0) < 1e-6);
    MS_CHECK(std::abs(qb1.first.at("gpu_memory_fraction").get<double>() - 0.271875) < 1e-6);

    const PolicyConfig pol_12g = PolicyConfig::from_preset("morphserve", 8, q_pair.first);
    const auto plan_12g = WorkerBudgetPlanner::compute_internvlu_memory_plan(
        40960.0,
        35000.0,
        260.0,
        4864LL * kMiB,
        pol_12g.super_pool_mib,
        pol_12g.fine_kv_pool_mib,
        pol_12g.super_handle_mib,
        pol_12g.allow_vmm_overflow,
        pol_12g.gpu_memory_fraction);
    MS_CHECK(plan_12g.at("quota_constrained").get<bool>());
    MS_CHECK(plan_12g.at("vmm_physical_pool_mib").get<int>() == 6688);
    MS_CHECK(plan_12g.at("pytorch_cap_mib").get<double>() + plan_12g.at("vmm_physical_pool_mib").get<double>() + 1408.0 <= 12288.0);

    const nlohmann::json ok_rep = {
        {"peak_pytorch_reserved_mib", 5100.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"vmm_overflow_creates", 0},
    };
    const auto v_ok = WorkerBudgetPlanner::verify_internvlu_memory_quota(ok_rep, pol_12g, 12.0);
    MS_CHECK(v_ok.at("within_quota").get<bool>());
    MS_CHECK(std::abs(v_ok.at("vmm_physical_pool_mib").get<double>() - 6688.0) < 1e-6);
    MS_CHECK(std::abs(v_ok.at("combined_physical_mib").get<double>() - 11788.0) < 1e-6);

    const nlohmann::json over_rep = {
        {"peak_pytorch_reserved_mib", 6000.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"vmm_overflow_creates", 0},
    };
    const auto v_over = WorkerBudgetPlanner::verify_internvlu_memory_quota(over_rep, pol_12g, 12.0);
    MS_CHECK(!v_over.at("within_quota").get<bool>());
    MS_CHECK(std::abs(v_over.at("combined_physical_mib").get<double>() - 12688.0) < 1e-6);

    const nlohmann::json ovf_rep = {
        {"peak_pytorch_reserved_mib", 5100.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"vmm_overflow_creates", 1},
    };
    MS_CHECK(!WorkerBudgetPlanner::verify_internvlu_memory_quota(ovf_rep, pol_12g, 12.0).at("within_quota").get<bool>());

    // Hardware NVML ceiling must be enforced jointly with `combined_physical_mib`.
    const nlohmann::json nvml_ok_rep = {
        {"peak_pytorch_reserved_mib", 5100.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"peak_nvml_used_mib", 12200.0},
        {"vmm_overflow_creates", 0},
    };
    const auto v_nvml_ok = WorkerBudgetPlanner::verify_internvlu_memory_quota(nvml_ok_rep, pol_12g, 12.0);
    MS_CHECK(v_nvml_ok.at("within_quota").get<bool>());
    MS_CHECK(v_nvml_ok.at("nvml_within_quota").get<bool>());
    MS_CHECK(std::abs(v_nvml_ok.at("peak_nvml_used_mib").get<double>() - 12200.0) < 1e-6);

    const nlohmann::json nvml_breach_rep = {
        {"peak_pytorch_reserved_mib", 5100.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"peak_nvml_used_mib", 12800.0},
        {"vmm_overflow_creates", 0},
    };
    const auto v_nvml_bad = WorkerBudgetPlanner::verify_internvlu_memory_quota(nvml_breach_rep, pol_12g, 12.0);
    MS_CHECK(!v_nvml_bad.at("within_quota").get<bool>());
    MS_CHECK(!v_nvml_bad.at("nvml_within_quota").get<bool>());
    MS_CHECK(std::abs(v_nvml_bad.at("peak_nvml_used_mib").get<double>() - 12800.0) < 1e-6);

    const nlohmann::json nvml_alias_breach_rep = {
        {"peak_pytorch_reserved_mib", 5100.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"nvml_peak_used_mib", 12500.0},
        {"vmm_overflow_creates", 0},
    };
    const auto v_nvml_alias = WorkerBudgetPlanner::verify_internvlu_memory_quota(nvml_alias_breach_rep, pol_12g, 12.0);
    MS_CHECK(!v_nvml_alias.at("within_quota").get<bool>());
    MS_CHECK(!v_nvml_alias.at("nvml_within_quota").get<bool>());

    const nlohmann::json nvml_per_rank_breach_rep = {
        {"peak_pytorch_reserved_mib", 5100.0},
        {"vmm_physical_pool_mib", 6688.0},
        {"peak_nvml_used_mib", 12100.0},
        {"peak_nvml_by_rank_mib", {{"0", 12100.0}, {"3", 12450.0}}},
        {"vmm_overflow_creates", 0},
    };
    const auto v_nvml_rank = WorkerBudgetPlanner::verify_internvlu_memory_quota(nvml_per_rank_breach_rep, pol_12g, 12.0);
    MS_CHECK(!v_nvml_rank.at("within_quota").get<bool>());
    MS_CHECK(!v_nvml_rank.at("nvml_within_quota").get<bool>());
    MS_CHECK(std::abs(v_nvml_rank.at("peak_nvml_used_mib").get<double>() - 12450.0) < 1e-6);
}

void test_morph_control_engine_transitions_slos_and_aggregation() {
    using namespace morphserve::control;

    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();

    // 1. `plan_turn_transition` on `tight_mot` & `bridge_mllm_dit`.
    const PolicyConfig pol_fission = PolicyConfig::from_preset("static_nccl_fission", 8);
    auto r_fission = std::make_shared<DualPathMorphRouter>(topo);
    r_fission->init_workers(
        8,
        [&](int g) { return pol_fission.role_of(g); },
        pol_fission.initial_alphas,
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}, {3, 16 * kGiB},
         {4, 16 * kGiB}, {5, 16 * kGiB}, {6, 16 * kGiB}, {7, 16 * kGiB}});
    MorphControlEngine eng_fission(pol_fission, topo, r_fission);

    const auto mut_plan = eng_fission.plan_turn_transition(
        "sess_f0", "ctx_f0", 0, 0, 0, 320 * kMiB, "dit_edit", 512, 20, 0.0);
    MS_CHECK(mut_plan.ship_mode == "nccl_static");
    // Pure causal cold Laplace prior: p_edit_hat = 0.5 -> gamma = 1.5
    MS_CHECK(std::abs(mut_plan.interleaved_roundtrip_gamma - 1.5) < 1e-9);
    MS_CHECK(mut_plan.needs_return_ship == true);
    MS_CHECK(mut_plan.ephemeral_gen_ctx == true);
    MS_CHECK(mut_plan.release_src_on_fwd == true);
    MS_CHECK(mut_plan.include_cfg_dup_on_wire == false);
    MS_CHECK(mut_plan.dit_ctx_id == "ctx_f0_gen_t0");
    MS_CHECK(r_fission->get_worker_state(mut_plan.dst_gpu).queue_wait_ms > 0.0);
    MS_CHECK(r_fission->get_worker_state(mut_plan.dst_gpu).kv_free_bytes < 16 * kGiB);

    // Online causal sliding edit-continuation estimator adapts purely from past observations:
    // Follow-up `dit_edit` raises gamma > 1.5; closing 1-turn T2I sessions lowers gamma < 1.5.
    eng_fission.observe_dit_turn("sess_f0", "dit_edit");  // second DiT turn on sess_f0 -> +1 edit continuation
    MS_CHECK(eng_fission.causal_roundtrip_gamma() > 1.60);
    for (int i = 0; i < 8; ++i) {
        const std::string t2i_sid = "t2i_1turn_" + std::to_string(i);
        eng_fission.observe_dit_turn(t2i_sid, "dit_t2i");
        eng_fission.observe_session_end(t2i_sid);
    }
    MS_CHECK(eng_fission.causal_roundtrip_gamma() < 1.35);

    // `twostage_shm` ships over SHM WITHOUT redundant CFG duplication on wire (`include_cfg_dup_on_wire == false`).
    const PolicyConfig pol_shm = PolicyConfig::from_preset("twostage_shm", 8);
    auto r_shm = std::make_shared<DualPathMorphRouter>(topo);
    r_shm->init_workers(
        8,
        [&](int g) { return pol_shm.role_of(g); },
        pol_shm.initial_alphas,
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}, {3, 16 * kGiB},
         {4, 16 * kGiB}, {5, 16 * kGiB}, {6, 16 * kGiB}, {7, 16 * kGiB}});
    MorphControlEngine eng_shm(pol_shm, topo, r_shm);
    const auto shm_plan = eng_shm.plan_turn_transition(
        "sess_shm", "ctx_shm", 1, 0, 0, 320 * kMiB, "dit_edit", 512, 20, 0.0);
    MS_CHECK(shm_plan.ship_mode == "shm_static");
    MS_CHECK(shm_plan.include_cfg_dup_on_wire == false);
    MS_CHECK(shm_plan.ephemeral_gen_ctx == true);
    MS_CHECK(shm_plan.needs_return_ship == true);
    MS_CHECK(shm_plan.dit_ctx_id == "ctx_shm_gen_t1");

    // `bridge_mllm_dit` (InternVL-U):
    // - under `morphserve` (`nccl_dual`): ships compact bridge, no return ship, preserves base ctx id.
    // - under `static_nccl_fission` (`nccl_static`): ephemeral gen ctx, no return ship, causally keeps source VLM ctx until teardown.
    const PolicyConfig pol_ivl = PolicyConfig::from_preset("morphserve", 8, {{"model_family", "internvl_u"}});
    auto r_ivl = std::make_shared<DualPathMorphRouter>(topo);
    r_ivl->init_workers(
        8,
        [](int) { return "hybrid"; },
        {{0, 0.0}, {1, 1.0}, {2, 1.0}, {3, 1.0}, {4, 1.0}, {5, 1.0}, {6, 1.0}, {7, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}, {3, 16 * kGiB},
         {4, 16 * kGiB}, {5, 16 * kGiB}, {6, 16 * kGiB}, {7, 16 * kGiB}});
    MorphControlEngine eng_ivl(pol_ivl, topo, r_ivl);
    const auto bridge_plan = eng_ivl.plan_turn_transition(
        "sess_ivl", "ctx_ivl", 0, 0, 0, 16 * kMiB, "dit_t2i", 1024, 16, 0.0);
    MS_CHECK(bridge_plan.decision.path == "state_ship");
    MS_CHECK(bridge_plan.ship_mode == "nccl_dual");
    MS_CHECK(bridge_plan.ephemeral_gen_ctx == false);
    MS_CHECK(bridge_plan.needs_return_ship == false);
    MS_CHECK(bridge_plan.release_src_on_fwd == true);
    MS_CHECK(bridge_plan.include_cfg_dup_on_wire == false);
    MS_CHECK(bridge_plan.dit_ctx_id == "ctx_ivl");

    const PolicyConfig pol_ivl_fis = PolicyConfig::from_preset("static_nccl_fission", 8, {{"model_family", "internvl_u"}});
    auto r_ivl_fis = std::make_shared<DualPathMorphRouter>(topo);
    r_ivl_fis->init_workers(
        8,
        [&](int g) { return pol_ivl_fis.role_of(g); },
        pol_ivl_fis.initial_alphas,
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}, {3, 16 * kGiB},
         {4, 16 * kGiB}, {5, 16 * kGiB}, {6, 16 * kGiB}, {7, 16 * kGiB}});
    MorphControlEngine eng_ivl_fis(pol_ivl_fis, topo, r_ivl_fis);
    const auto bridge_fis = eng_ivl_fis.plan_turn_transition(
        "sess_ivl_f", "ctx_ivl_f", 2, 0, 0, 16 * kMiB, "dit_t2i", 1024, 16, 0.0);
    MS_CHECK(bridge_fis.ship_mode == "nccl_static");
    MS_CHECK(bridge_fis.ephemeral_gen_ctx == true);
    MS_CHECK(bridge_fis.needs_return_ship == false);
    MS_CHECK(bridge_fis.release_src_on_fwd == false);
    MS_CHECK(bridge_fis.dit_ctx_id == "ctx_ivl_f_gen_t2");

    // 2. `deterministic_think_dist_s` shared helper checks.
    std::set<int> distinct_tenths;
    for (int i = 0; i < 32; ++i) {
        const std::string sid = "sess_think_" + std::to_string(i);
        const double v1 = MorphControlEngine::deterministic_think_dist_s(sid, 1, 2.0, 25.0, "lognormal", 6.0, 0.75);
        const double v2 = MorphControlEngine::deterministic_think_dist_s(sid, 1, 2.0, 25.0, "lognormal", 6.0, 0.75);
        MS_CHECK(v1 == v2);
        MS_CHECK(v1 >= 2.0 && v1 <= 25.0);
        distinct_tenths.insert(static_cast<int>(std::round(v1 * 10.0)));
    }
    MS_CHECK(distinct_tenths.size() >= 10);
    MS_CHECK(std::abs(MorphControlEngine::deterministic_think_dist_s("s", 1, 2.0, 25.0, "constant", 6.0, 0.75) - 6.0) < 1e-12);
    MS_CHECK(MorphControlEngine::deterministic_think_dist_s("s", 1, 0.0, 0.0, "lognormal", 6.0, 0.75) == 0.0);

    // 3. `evaluate_session_slos`: `"strict_max"` MUST behave identically to `"token_max"`.
    std::vector<double> tpots_1_outlier(19, 50.0);
    tpots_1_outlier.push_back(250.0);
    const std::vector<double> ttfts_ok = {300.0};
    const std::vector<double> dits_ok = {4000.0};
    const std::vector<int> heights_ok = {512};
    const std::vector<int> steps_ok = {20};

    const PolicyConfig pol_p95 = PolicyConfig::from_preset("morphserve", 8, {{"ar_tpot_slo_mode", "turn_p95"}});
    const PolicyConfig pol_tmax = PolicyConfig::from_preset("morphserve", 8, {{"ar_tpot_slo_mode", "token_max"}});
    const PolicyConfig pol_smax = PolicyConfig::from_preset("morphserve", 8, {{"ar_tpot_slo_mode", "strict_max"}});

    const auto r_p95 = MorphControlEngine::evaluate_session_slos(
        pol_p95, ttfts_ok, tpots_1_outlier, dits_ok, heights_ok, steps_ok, {tpots_1_outlier});
    const auto r_tmax = MorphControlEngine::evaluate_session_slos(
        pol_tmax, ttfts_ok, tpots_1_outlier, dits_ok, heights_ok, steps_ok, {tpots_1_outlier});
    const auto r_smax = MorphControlEngine::evaluate_session_slos(
        pol_smax, ttfts_ok, tpots_1_outlier, dits_ok, heights_ok, steps_ok, {tpots_1_outlier});
    MS_CHECK(r_p95.at("ar_slo_met").get<bool>() == true);
    MS_CHECK(r_tmax.at("ar_slo_met").get<bool>() == false);
    MS_CHECK(r_smax.at("ar_slo_met").get<bool>() == false);
    MS_CHECK(r_smax == r_tmax);

    // `slo_time_scale` tightens AR TPOT cap cleanly (80 ms passes at 1.0x=101.40ms, fails at 0.5x=50.70ms).
    const auto r_1x = MorphControlEngine::evaluate_session_slos(
        pol_p95, {200.0}, {80.0, 80.0}, {4000.0}, {512}, {20}, {{80.0, 80.0}}, 1.0);
    const auto r_half = MorphControlEngine::evaluate_session_slos(
        pol_p95, {200.0}, {80.0, 80.0}, {4000.0}, {512}, {20}, {{80.0, 80.0}}, 0.5);
    MS_CHECK(r_1x.at("ar_slo_met").get<bool>() == true);
    MS_CHECK(r_half.at("ar_slo_met").get<bool>() == false);

    // Modality-normalized AR TTFT in `evaluate_session_slos`: 300ms fails text-only (250ms), 1800ms passes 512^2 image (2800ms).
    const auto r_text_fail = MorphControlEngine::evaluate_session_slos(
        pol_p95, {300.0}, {60.0}, {}, {}, {}, {{60.0}}, 1.0, {0}, {0}, {512});
    const auto r_img_ok = MorphControlEngine::evaluate_session_slos(
        pol_p95, {1800.0}, {60.0}, {}, {}, {}, {{60.0}}, 1.0, {1}, {1}, {512});
    MS_CHECK(r_text_fail.at("ar_slo_met").get<bool>() == false);
    MS_CHECK(r_img_ok.at("ar_slo_met").get<bool>() == true);

    // 4. Canonical `aggregate_cluster_run_report`: cooldown window, actual-rate goodput, `vmm_physical_pool_mib`,
    //    real-time `alpha_timeline`, `latency_breakdown_ms`, `nvml_sm_util_mean_pct`, InternVL-U 16-step parity,
    //    and unbiased `per_turn_stats` + improper DiT CDF.
    const PolicyConfig pol_win = PolicyConfig::from_preset(
        "morphserve",
        8,
        {
            {"steady_window_mode", "time"},
            {"warmup_window_s", 60.0},
            {"steady_window_s", 180.0},
            {"cooldown_s", 30.0},
        });
    auto mk_out = [](const std::string& sid, double arr_s, const std::string& st, bool ok_slo) -> nlohmann::json {
        return {
            {"session_id", sid},
            {"quadrant", "interleaved_co_creation"},
            {"arrival_offset_s", arr_s},
            {"status", st},
            {"e2e_ms", 12000.0},
            {"active_jct_ms", 6000.0},
            {"think_time_ms", 6000.0},
            {"planned_turns", 2},
            {"planned_ar_turns", 1},
            {"planned_dit_turns", 1},
            {"ar_ttfts_ms", st == "ok" ? nlohmann::json::array({220.0}) : nlohmann::json::array()},
            {"ar_tpots_ms", st == "ok" ? nlohmann::json::array({50.0, 52.0}) : nlohmann::json::array()},
            {"dit_turns_ms", st == "ok" ? nlohmann::json::array({4200.0}) : nlohmann::json::array()},
            {"dit_turn_heights", st == "ok" ? nlohmann::json::array({512}) : nlohmann::json::array()},
            {"dit_turn_steps", st == "ok" ? nlohmann::json::array({20}) : nlohmann::json::array()},
            {"ar_slo_met", ok_slo},
            {"dit_slo_met", ok_slo},
            {"joint_slo_met", ok_slo},
            {"resident_alpha_sample", 0.99},
            {"turn_records",
             nlohmann::json::array({
                 {{"turn_idx", 0}, {"modality_plan", "ar_only"}, {"status", st}, {"ar_ttft_ms", 220.0}, {"ar_tpots_ms", nlohmann::json::array({50.0, 52.0})}, {"queue_ms", 12.0}, {"preempt_yield_ms", 5.0}},
                 {{"turn_idx", 1}, {"modality_plan", "dit_edit"}, {"status", st}, {"dit_ms", 4200.0}, {"height", 512}, {"dit_steps", 20}, {"h2d_weight_ms", 40.0}, {"kv_transfer_ms", 18.0}, {"vae_ms", 52.6}},
             })},
        };
    };
    const nlohmann::json outcomes_win = nlohmann::json::array({
        mk_out("w0", 15.0, "oom", false),
        mk_out("s0", 80.0, "ok", true),
        mk_out("s1", 150.0, "ok", true),
        mk_out("d0", 260.0, "oom", false),
    });
    const nlohmann::json wstats = {
        {"nvml_sm_util_mean_pct", 78.5},
        {"alpha_timeline",
         nlohmann::json::array({
             {{"t_s", 12.0}, {"mean_alpha", 0.25}},
             {{"t_s", 85.0}, {"mean_alpha", 0.75}},
         })},
        {"workers",
         nlohmann::json::array({
             {
                 {"nvml_peak_used_mib", 11800.0},
                 {"pytorch_reserved_mib", 5100.0},
                 {"vmm_stats", {{"pool_total_bytes", 6688LL * kMiB}, {"kv_swap_outs_total", 4}, {"kv_swap_ins_total", 3}}},
             },
             {
                 {"nvml_peak_used_mib", 11500.0},
                 {"pytorch_reserved_mib", 4900.0},
                 {"vmm_physical_pool_mib", 6688.0},
                 {"kv_host_swap_outs", 2},
                 {"kv_host_swap_ins", 1},
             },
         })},
    };
    const auto rep = MorphControlEngine::aggregate_cluster_run_report(
        pol_win, "unit_canonical_window", 0.5, 300.0, 0.0, outcomes_win, wstats);

    // Steady window: [60.0, min(240.0, 260.0 - 30.0)] == [60.0, 230.0] (170.0 s), actual-rate goodput = 2 / 170.0.
    MS_CHECK(rep.at("steady_state_sessions").get<int>() == 2);
    MS_CHECK(std::abs(rep.at("steady_window_end_s").get<double>() - 230.0) < 1e-6);
    const double expected_steady_rps = round_4(2.0 / 170.0);
    MS_CHECK(std::abs(rep.at("actual_steady_arrival_qps").get<double>() - expected_steady_rps) < 1e-6);
    MS_CHECK(std::abs(rep.at("joint_slo_goodput_rps").get<double>() - expected_steady_rps) < 1e-6);
    MS_CHECK(std::abs(rep.at("steady_joint_slo_goodput_rps").get<double>() - expected_steady_rps) < 1e-6);
    MS_CHECK(std::abs(rep.at("steady_turn_goodput_tps").get<double>() - round_4(4.0 / 170.0)) < 1e-6);
    MS_CHECK(std::abs(rep.at("joint_slo_attainment_pct").get<double>() - 100.0) < 1e-6);
    MS_CHECK(std::abs(rep.at("steady_joint_slo_attainment_pct").get<double>() - 100.0) < 1e-6);
    MS_CHECK(rep.at("actual_arrival_qps").get<double>() > 0.0);
    MS_CHECK(std::abs(rep.at("full_trace_joint_slo_attainment_pct").get<double>() - 50.0) < 1e-6);
    MS_CHECK(std::abs(rep.at("vmm_physical_pool_mib").get<double>() - 6688.0) < 1e-6);
    MS_CHECK(rep.at("kv_host_swap_outs").get<int>() == 6);
    MS_CHECK(rep.at("kv_host_swap_ins").get<int>() == 4);
    MS_CHECK(std::abs(rep.at("nvml_sm_util_mean_pct").get<double>() - 78.5) < 1e-6);
    MS_CHECK(std::abs(rep.at("latency_breakdown_ms").at("vae_ms").at("mean").get<double>() - 52.6) < 1e-6);
    MS_CHECK(std::abs(rep.at("latency_breakdown_ms").at("queue_ms").at("mean").get<double>() - 12.0) < 1e-6);
    // Verify real-time `alpha_timeline` took precedence over session `resident_alpha_sample = 0.99`.
    bool checked_alpha_bucket = false;
    for (const auto& b : rep.at("time_series_10s")) {
        if (std::abs(b.at("t_start_s").get<double>() - 80.0) < 1e-6) {
            MS_CHECK(std::abs(b.at("mean_alpha").get<double>() - 0.75) < 1e-6);
            checked_alpha_bucket = true;
        }
    }
    MS_CHECK(checked_alpha_bucket);
    MS_CHECK(std::abs(rep.at("slo_config").at("dit_1024_slo_ms").get<double>() - 57219.60) < 1e-6);
    MS_CHECK(std::abs(rep.at("slo_curve_by_dit_k").at("3.0x").at("dit_1024_slo_ms").get<double>() - 57219.60) < 1e-6);

    // InternVL-U 16-step 512px & 1024px parity in `slo_config`, `slo_curve_by_k`, and `slo_curve_by_dit_k`.
    const PolicyConfig pol_ivl_win = PolicyConfig::from_preset(
        "morphserve",
        8,
        {{"model_family", "internvl_u"}, {"steady_window_mode", "time"}, {"warmup_window_s", 60.0}, {"steady_window_s", 180.0}});
    const auto rep_ivl = MorphControlEngine::aggregate_cluster_run_report(
        pol_ivl_win, "unit_ivl_steps", 0.5, 300.0, 0.0, outcomes_win, wstats);
    MS_CHECK(std::abs(rep_ivl.at("slo_config").at("dit_512_slo_ms").get<double>() - 7484.40) < 1e-6);
    MS_CHECK(std::abs(rep_ivl.at("slo_config").at("dit_1024_slo_ms").get<double>() - 21374.40) < 1e-6);
    MS_CHECK(std::abs(rep_ivl.at("slo_curve_by_k").at("3.0x").at("dit_1024_slo_ms").get<double>() - 21374.40) < 1e-6);
    MS_CHECK(std::abs(rep_ivl.at("slo_curve_by_dit_k").at("3.0x").at("dit_1024_slo_ms").get<double>() - 21374.40) < 1e-6);

    // D1-D5 planned-turns denominator + unbiased `per_turn_stats` + improper DiT CDF with mid-session OOM.
    const PolicyConfig pol_trim = PolicyConfig::from_preset(
        "morphserve",
        8,
        {{"steady_window_mode", "session_trim"}, {"steady_state_trim_frac", 0.0}});
    const nlohmann::json out_a = {
        {"session_id", "s_a"},
        {"arrival_offset_s", 80.0},
        {"status", "ok"},
        {"e2e_ms", 42000.0},
        {"active_jct_ms", 36000.0},
        {"think_time_ms", 6000.0},
        {"planned_turns", 4},
        {"planned_ar_turns", 3},
        {"planned_dit_turns", 2},
        {"ar_ttfts_ms", nlohmann::json::array({180.0, 200.0, 350.0})},
        {"ar_tpots_ms", nlohmann::json::array({55.0, 60.0, 58.0})},
        {"ar_turn_tpots_ms", nlohmann::json::array({{55.0}, {60.0}, {58.0}})},
        {"dit_turns_ms", nlohmann::json::array({12000.0, 17500.0})},
        {"dit_turn_heights", nlohmann::json::array({512, 512})},
        {"dit_turn_steps", nlohmann::json::array({20, 20})},
        {"ar_slo_met", true},
        {"dit_slo_met", false},
        {"joint_slo_met", false},
        {"turn_records",
         nlohmann::json::array({
             {{"turn_idx", 0}, {"modality_plan", "ar_only"}, {"status", "ok"}, {"ar_ttft_ms", 180.0}, {"ar_tpot_p95_ms", 55.0}, {"has_image", false}},
             {{"turn_idx", 1}, {"modality_plan", "cot_then_dit"}, {"status", "ok"}, {"ar_ttft_ms", 200.0}, {"ar_tpot_p95_ms", 60.0}, {"has_image", false}, {"dit_ms", 12000.0}, {"height", 512}, {"dit_steps", 20}},
             {{"turn_idx", 2}, {"modality_plan", "ar_only"}, {"status", "ok"}, {"ar_ttft_ms", 350.0}, {"ar_tpot_p95_ms", 58.0}, {"has_image", true}, {"num_images", 1}, {"image_res", 512}},
             {{"turn_idx", 3}, {"modality_plan", "dit_edit"}, {"status", "ok"}, {"dit_ms", 17500.0}, {"height", 512}, {"dit_steps", 20}},
         })},
    };
    const nlohmann::json out_b = {
        {"session_id", "s_b"},
        {"arrival_offset_s", 120.0},
        {"status", "oom"},
        {"e2e_ms", 5000.0},
        {"active_jct_ms", 5000.0},
        {"planned_turns", 4},
        {"planned_ar_turns", 2},
        {"planned_dit_turns", 2},
        {"ar_ttfts_ms", nlohmann::json::array({190.0})},
        {"ar_tpots_ms", nlohmann::json::array({50.0})},
        {"dit_turns_ms", nlohmann::json::array()},
        {"ar_slo_met", false},
        {"dit_slo_met", false},
        {"joint_slo_met", false},
        {"turn_records",
         nlohmann::json::array({
             {{"turn_idx", 0}, {"modality_plan", "ar_only"}, {"status", "ok"}, {"ar_ttft_ms", 190.0}, {"ar_tpot_p95_ms", 50.0}, {"has_image", false}},
             {{"turn_idx", 1}, {"modality_plan", "dit_edit"}, {"status", "oom"}, {"height", 512}, {"dit_steps", 20}},
         })},
    };
    const auto rep_d = MorphControlEngine::aggregate_cluster_run_report(
        pol_trim, "unit_d1_d5", 0.5, 200.0, 0.0, nlohmann::json::array({out_a, out_b}), nlohmann::json::array());
    MS_CHECK(rep_d.at("steady_planned_turns").get<int>() == 8);
    MS_CHECK(rep_d.at("steady_completed_turns").get<int>() == 5);
    MS_CHECK(std::abs(rep_d.at("steady_turn_survival_pct").get<double>() - 62.5) < 1e-6);
    MS_CHECK(std::abs(rep_d.at("steady_turn_slo_attainment_pct").get<double>() - 50.0) < 1e-6);
    MS_CHECK(std::abs(rep_d.at("slo_curve_by_dit_k").at("2.0x").at("turn_attainment_pct").get<double>() - 37.5) < 1e-6);
    MS_CHECK(std::abs(rep_d.at("slo_curve_by_dit_k").at("4.0x").at("session_attainment_pct").get<double>() - 50.0) < 1e-6);
    // Unbiased per_turn_stats: turn_2 & turn_3 include dead session s_b (total == 2, unreached == 1, survival == 50%).
    MS_CHECK(rep_d.at("per_turn_stats").at("turn_2").at("total").get<int>() == 2);
    MS_CHECK(rep_d.at("per_turn_stats").at("turn_2").at("unreached").get<int>() == 1);
    MS_CHECK(std::abs(rep_d.at("per_turn_stats").at("turn_2").at("survival_pct").get<double>() - 50.0) < 1e-6);
    MS_CHECK(rep_d.at("per_turn_stats").at("turn_3").at("total").get<int>() == 2);
    MS_CHECK(rep_d.at("per_turn_stats").at("turn_3").at("unreached").get<int>() == 1);
    // Improper DiT CDF uses planned DiT turns (4) as denominator: 2 ok / 4 planned == 50.0%, p90 is null.
    MS_CHECK(std::abs(rep_d.at("dit_turn_survival_pct").get<double>() - 50.0) < 1e-6);
    MS_CHECK(std::abs(rep_d.at("all_session_dit_p50_ms").get<double>() - 17500.0) < 1e-6);
    MS_CHECK(rep_d.at("all_session_dit_p90_ms").is_null());

    // Session-level AR/DiT SLO denominators exclude sessions without that modality.
    const nlohmann::json pure_ar_fail = {
        {"session_id", "pure_ar"},
        {"arrival_offset_s", 1.0},
        {"status", "ok"},
        {"planned_turns", 1},
        {"planned_ar_turns", 1},
        {"planned_dit_turns", 0},
        {"ar_ttfts_ms", nlohmann::json::array({999.0})},
        {"ar_tpots_ms", nlohmann::json::array({50.0})},
        {"ar_slo_met", false},
        {"dit_slo_met", true},
        {"joint_slo_met", false},
    };
    const nlohmann::json pure_dit_ok = {
        {"session_id", "pure_dit"},
        {"arrival_offset_s", 2.0},
        {"status", "ok"},
        {"planned_turns", 1},
        {"planned_ar_turns", 0},
        {"planned_dit_turns", 1},
        {"dit_turns_ms", nlohmann::json::array({4500.0})},
        {"dit_turn_heights", nlohmann::json::array({512})},
        {"dit_turn_steps", nlohmann::json::array({20})},
        {"ar_slo_met", true},
        {"dit_slo_met", true},
        {"joint_slo_met", true},
    };
    const auto rep_mod = MorphControlEngine::aggregate_cluster_run_report(
        pol_trim, "unit_mod_denom", 1.0, 10.0, 0.0, nlohmann::json::array({pure_ar_fail, pure_dit_ok}), nlohmann::json::array());
    MS_CHECK(rep_mod.at("steady_sessions_with_ar").get<int>() == 1);
    MS_CHECK(rep_mod.at("steady_sessions_with_dit").get<int>() == 1);
    MS_CHECK(std::abs(rep_mod.at("steady_ar_slo_attainment_pct").get<double>() - 0.0) < 1e-6);
    MS_CHECK(std::abs(rep_mod.at("steady_dit_slo_attainment_pct").get<double>() - 100.0) < 1e-6);
    // New Mean latency + P99 improper CDF + policy-mode report fields.
    MS_CHECK(rep_mod.contains("ar_ttft_mean_ms") && std::abs(rep_mod.at("ar_ttft_mean_ms").get<double>() - 999.0) < 1e-6);
    MS_CHECK(rep_mod.contains("dit_turn_mean_ms") && std::abs(rep_mod.at("dit_turn_mean_ms").get<double>() - 4500.0) < 1e-6);
    MS_CHECK(rep_mod.contains("all_session_e2e_p99_ms"));
    MS_CHECK(rep_mod.contains("all_session_dit_p99_ms"));
    MS_CHECK(rep_mod.contains("all_session_active_jct_p99_ms"));
    MS_CHECK(rep_mod.contains("nvml_mem_util_mean_pct"));
    MS_CHECK(rep_mod.contains("effective_hbm_util_mean_pct"));
    MS_CHECK(rep_mod.contains("kv_swap_hit_rate_pct"));

    // Live KV recompute telemetry aggregation across workers (`kv_recompute_evictions/restores/total_ms`).
    const nlohmann::json recomp_workers = nlohmann::json::array({
        {{"kv_recompute_evictions", 3}, {"kv_recompute_restores", 2}, {"kv_recompute_total_ms", 420.5}},
        {{"kv_recompute_evictions", 1}, {"kv_recompute_restores", 1}, {"kv_recompute_total_ms", 180.25}},
    });
    const auto rep_recomp = MorphControlEngine::aggregate_cluster_run_report(
        PolicyConfig::from_preset("morphserve_kv_recompute", 2),
        "unit_recomp_agg",
        1.0,
        10.0,
        0.0,
        nlohmann::json::array({pure_dit_ok}),
        recomp_workers);
    MS_CHECK(rep_recomp.at("kv_recompute_evictions").get<int>() == 4);
    MS_CHECK(rep_recomp.at("kv_recompute_events").get<int>() == 3);
    MS_CHECK(std::abs(rep_recomp.at("kv_recompute_total_ms").get<double>() - 600.75) < 1e-6);
}

void test_performance_atlas_3d_and_fallbacks() {
    using namespace morphserve::control;

    const PerformanceAtlas atlas = PerformanceAtlas::a100_default();
    const int64_t bagel_exp = 12446LL * kMiB;

    // 1. Live Wave-2 A100 calibrated anchors (11.04 GB/s solo VMM H2D):
    // 1024^2 alpha=0.0 -> 194.30 ms (vs legacy ~1182 ms), 512^2 alpha=0.0 -> 967.46 ms.
    const auto a1024_0 = atlas.estimate_morph_stall("bagel", 1024, 0.0, false, bagel_exp, 11.04, 1093.0, 11.41);
    const auto leg1024_0 = PerformanceAtlas::estimate_legacy_analytical(0.0, bagel_exp, 11.04, 1093.0, 11.41, 0.90);
    MS_CHECK(a1024_0.from_atlas);
    MS_CHECK(std::abs(a1024_0.exposed_stall_ms - 194.30) < 0.05);
    MS_CHECK(leg1024_0.exposed_stall_ms > 1100.0);
    MS_CHECK(leg1024_0.exposed_stall_ms > 3.0 * a1024_0.exposed_stall_ms);
    const auto a512_0 = atlas.estimate_morph_stall("bagel", 512, 0.0, false, bagel_exp, 11.04, 281.0, 11.41);
    MS_CHECK(a512_0.from_atlas && std::abs(a512_0.exposed_stall_ms - 967.46) < 0.05);

    // 2. Live Wave-2 A100 1024^2 alpha=0.5 steady (48.46 ms) and post-eviction alpha=0.75 (280.90 ms vs legacy 0 ms).
    const auto a1024_50 = atlas.estimate_morph_stall("bagel", 1024, 0.50, false, bagel_exp, 11.04, 1093.0, 11.41);
    MS_CHECK(a1024_50.from_atlas && std::abs(a1024_50.exposed_stall_ms - 48.46) < 0.05);
    const auto a1024_pe = atlas.estimate_morph_stall("bagel", 1024, 0.75, true, bagel_exp, 11.04, 1093.0, 11.41);
    const auto leg1024_75 = PerformanceAtlas::estimate_legacy_analytical(0.75, bagel_exp, 11.04, 1093.0, 11.41, 0.90);
    MS_CHECK(a1024_pe.from_atlas && std::abs(a1024_pe.exposed_stall_ms - 280.90) < 0.05);
    MS_CHECK(leg1024_75.exposed_stall_ms < 1e-6);

    // 2b. Verify exact 2-stage flow-shop analytical model (Eq. 1 without heuristic rho):
    // 512^2 alpha=0.50 predicts 347.19 ms (within 10 ms of Wave-2 live 339.13 ms!),
    // post_evict with p >= 1 still hides H2D via prefix, while post_evict with p < 1 exposes full H2D.
    const auto pipe512_50 = PerformanceAtlas::estimate_pipeline_analytical(0.50, false, bagel_exp, 11.04, 281.0, 11.41, 0.90, 28);
    MS_CHECK(std::abs(pipe512_50.exposed_stall_ms - 347.19) < 1.0);
    MS_CHECK(std::abs(pipe512_50.exposed_stall_ms - 339.13) < 12.0);
    const auto pipe512_50_pe = PerformanceAtlas::estimate_pipeline_analytical(0.50, true, bagel_exp, 11.04, 281.0, 11.41, 0.90, 28);
    MS_CHECK(std::abs(pipe512_50_pe.exposed_stall_ms - pipe512_50.exposed_stall_ms) < 1e-6);
    const auto pipe512_0_pe = PerformanceAtlas::estimate_pipeline_analytical(0.0, true, bagel_exp, 11.04, 281.0, 11.41, 0.90, 28);
    MS_CHECK(std::abs(pipe512_0_pe.exposed_stall_ms - pipe512_0_pe.raw_h2d_ms) < 1e-6);
    // Fractional sub-layer missing tail (0 < m < 1, e.g. alpha=0.99 -> m=0.28) must never exceed raw_h2d_ms.
    const auto pipe_sublayer = PerformanceAtlas::estimate_pipeline_analytical(0.99, false, bagel_exp, 11.04, 0.0, 11.41, 0.90, 28);
    MS_CHECK(pipe_sublayer.exposed_stall_ms >= 0.0 && pipe_sublayer.exposed_stall_ms <= pipe_sublayer.raw_h2d_ms + 1e-6);

    // 3. Smooth piecewise-linear interpolation at intermediate alpha=0.25 and resolution=768.
    const auto a1024_25 = atlas.estimate_morph_stall("bagel", 1024, 0.25, false, bagel_exp, 11.04, 1093.0, 11.41);
    MS_CHECK(a1024_25.from_atlas);
    MS_CHECK(a1024_25.exposed_stall_ms > a1024_50.exposed_stall_ms &&
             a1024_25.exposed_stall_ms < a1024_0.exposed_stall_ms);
    const auto a768_50 = atlas.estimate_morph_stall("bagel", 768, 0.50, false, bagel_exp, 11.04, 600.0, 11.41);
    const auto a512_50 = atlas.estimate_morph_stall("bagel", 512, 0.50, false, bagel_exp, 11.04, 281.0, 11.41);
    MS_CHECK(a768_50.from_atlas);
    MS_CHECK(a768_50.exposed_stall_ms > a1024_50.exposed_stall_ms &&
             a768_50.exposed_stall_ms < a512_50.exposed_stall_ms);

    // 4. Uncalibrated hardware (e.g. H100 Gen5 32 GB/s or custom 6 GiB expert) falls back to pipeline analytical.
    const auto h100_fb = atlas.estimate_morph_stall("bagel", 1024, 0.0, false, bagel_exp, 32.0, 400.0, 6.0);
    MS_CHECK(!h100_fb.from_atlas);
    MS_CHECK(h100_fb.hidden_frac > 0.70);
    const auto custom_fb = atlas.estimate_morph_stall("bagel", 512, 0.50, false, 6000LL * kMiB, 11.04, 200.0, 12.0);
    MS_CHECK(!custom_fb.from_atlas);

    // 5. 3rd axis (`colocated_ar_b`) sublinear stretch & router Path-A/B awareness.
    const double s0 = atlas.dit_step_stretch_factor("bagel", 512, 0);
    const double s1 = atlas.dit_step_stretch_factor("bagel", 512, 1);
    const double s8 = atlas.dit_step_stretch_factor("bagel", 512, 8);
    MS_CHECK(std::abs(s0 - 1.0) < 1e-9);
    MS_CHECK(s1 > 1.0 && s8 > s1 && s8 < 2.0 * s1);

    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
    DualPathMorphRouter r_atlas(topo, nullptr, default_operator_profile(), std::nullopt, 11.41, 0.90, true, true, 128LL * kMiB, "atlas_3d");
    DualPathMorphRouter r_legacy(topo, nullptr, default_operator_profile(), std::nullopt, 11.41, 0.90, true, true, 128LL * kMiB, "legacy_analytical");

    // 1024^2 alpha=0.0 with 3.8 GiB KV (gamma=2 on asymmetric gen peer): legacy overestimates Path B
    // (~1503 ms @ 8.75 GB/s) and ships via Path A (~756 ms); atlas_3d predicts ~515 ms and stays in-place!
    // Meanwhile, on a unified hybrid peer (no return-ship), Eq. (2) uses gamma=1.0 (~379 ms) and ships!
    std::map<int, WorkerState> ws_map;
    WorkerState w0;
    w0.gpu_id = 0;
    w0.expert_alpha = 0.0;
    w0.kv_free_bytes = 16LL * kGiB;
    WorkerState w1;
    w1.gpu_id = 1;
    w1.role = "gen";
    w1.expert_alpha = 1.0;
    w1.kv_free_bytes = 16LL * kGiB;
    ws_map[0] = w0;
    ws_map[1] = w1;

    CPTGRequestSpec req1024;
    req1024.req_id = "atlas_vs_legacy_1024";
    req1024.src_gpu = 0;
    req1024.architecture = "tight_mot";
    req1024.model_family = "bagel";
    req1024.kv_bytes = 3800LL * kMiB;
    req1024.gen_expert_bytes = bagel_exp;
    req1024.dit_step1_ms = 1093.0;
    req1024.resolution = 1024;
    req1024.interleaved_roundtrip_gamma = 2;

    const RouteDecision d_atlas = r_atlas.decide(req1024, &ws_map, 0.0);
    const RouteDecision d_legacy = r_legacy.decide(req1024, &ws_map, 0.0);
    MS_CHECK(d_atlas.path == "in_place_morph" && d_atlas.t_morph_ms < 560.0);
    MS_CHECK(d_legacy.path == "state_ship" && d_legacy.t_morph_ms > 2.1 * d_atlas.t_morph_ms);

    // Unified hybrid peer: follow-up AR runs locally -> gamma=1.0 (t_ship ~379 ms < t_morph ~515 ms).
    ws_map[1].role = "hybrid";
    const RouteDecision d_unified = r_atlas.decide(req1024, &ws_map, 0.0);
    MS_CHECK(d_unified.path == "state_ship" && d_unified.t_ship_ms < 420.0);

    // Eq. (2) state_ship to a partial-residency peer (alpha < 1.0) MUST reserve a PCIe pacer slot.
    auto ship_pacer = std::make_shared<morphserve::runtime::HalfNodeH2DPacer>(topo.gpu_to_group_map(), 1);
    DualPathMorphRouter r_ship_pacer(topo, ship_pacer);
    r_ship_pacer.init_workers(
        2,
        [](int) { return "hybrid"; },
        {{0, 0.0}, {1, 0.5}},
        {{0, 16LL * kGiB}, {1, 16LL * kGiB}});
    CPTGRequestSpec req_ship_partial;
    req_ship_partial.req_id = "ship_partial_peer_pacer";
    req_ship_partial.src_gpu = 0;
    req_ship_partial.architecture = "tight_mot";
    req_ship_partial.model_family = "bagel";
    req_ship_partial.kv_bytes = 64LL * kMiB;
    req_ship_partial.gen_expert_bytes = bagel_exp;
    req_ship_partial.dit_step1_ms = 281.0;
    req_ship_partial.resolution = 512;
    auto [dec_sp, sm_sp] = r_ship_pacer.plan_and_reserve_transition(
        "dual_path", {}, {}, req_ship_partial, 5000.0, nullptr, {}, true, 100.0);
    MS_CHECK(dec_sp.path == "state_ship" && dec_sp.dst_gpu == 1 && sm_sp == "nccl_dual");
    MS_CHECK(ship_pacer->predicted_wait_ms(1, 100.0) > 100.0);
    // route_batch without pacer must still promote partial-residency peer alpha -> 1.0 after state_ship.
    std::map<int, WorkerState> ws_batch;
    ws_batch[0] = WorkerState{0, "hybrid", 0.0, 0.0, 0, 16LL * kGiB, 1, false, 0, 0, 0.0, ""};
    ws_batch[1] = WorkerState{1, "hybrid", 0.5, 0.0, 0, 16LL * kGiB, 1, false, 0, 0, 0.0, ""};
    DualPathMorphRouter r_nopacer(topo, nullptr);
    const auto batch_decs = r_nopacer.route_batch({req_ship_partial, req_ship_partial}, ws_batch, 100.0);
    MS_CHECK(batch_decs.size() == 2 && batch_decs[0].path == "state_ship" && batch_decs[0].dst_gpu == 1);
    MS_CHECK(batch_decs[1].t_ship_ms < batch_decs[0].t_ship_ms + 4500.0);
    const auto a512_slow = atlas.estimate_morph_stall("bagel", 512, 0.0, false, bagel_exp, 8.89, 281.0, 11.41);
    MS_CHECK(a512_slow.from_atlas && a512_slow.exposed_stall_ms <= a512_slow.raw_h2d_ms + 1e-6);

    // Hot-busy tight-MoT migration hysteresis: two hot GPUs (alpha=1.0) with a noisy 400 ms queue delta
    // must NOT ship a 400 MiB KV cache between busy peers, whereas an idle peer or a 3000 ms delta still ships.
    std::map<int, WorkerState> ws_hyst;
    WorkerState wh0{0, "hybrid", 1.0, 5400.0, 0, 8LL * kGiB, 1, false, 0, 0, 0.0, ""};
    WorkerState wh1{1, "hybrid", 1.0, 5000.0, 0, 8LL * kGiB, 1, false, 0, 0, 0.0, ""};
    ws_hyst[0] = wh0;
    ws_hyst[1] = wh1;
    CPTGRequestSpec req_hyst;
    req_hyst.req_id = "hot_busy_hyst";
    req_hyst.src_gpu = 0;
    req_hyst.architecture = "tight_mot";
    req_hyst.model_family = "bagel";
    req_hyst.kv_bytes = 400LL * kMiB;
    req_hyst.gen_expert_bytes = bagel_exp;
    req_hyst.resolution = 512;
    MS_CHECK(r_atlas.decide(req_hyst, &ws_hyst, 0.0).path == "in_place_morph");
    ws_hyst[1].queue_wait_ms = 0.0;  // Idle peer immediately accepts Path-A offload.
    MS_CHECK(r_atlas.decide(req_hyst, &ws_hyst, 0.0).path == "state_ship");

    // Bounded single-turn colocated AR stretch: a 60s queue with 1 active AR turn stretches ONLY
    // the currently executing turn (~5.6s * 0.48 = ~2.7s), NOT the entire 60s queue (+28.8s)!
    WorkerState w_long;
    w_long.gpu_id = 0;
    w_long.expert_alpha = 1.0;
    w_long.queue_wait_ms = 60000.0;
    w_long.colocated_ar_b = 1;
    CPTGRequestSpec req512;
    req512.req_id = "bounded_coloc_stretch";
    req512.src_gpu = 0;
    req512.model_family = "bagel";
    req512.resolution = 512;
    req512.dit_step1_ms = 280.0;
    req512.dit_total_steps = 20;
    const double q_stretched_ms = r_atlas.evaluate_path_b_morph_ms(req512, w_long, 0.0).first;
    MS_CHECK(q_stretched_ms > 62000.0 && q_stretched_ms < 64000.0);

    // JSON round-trip preserves exact entries.
    const PerformanceAtlas rt = PerformanceAtlas::from_json(atlas.to_json());
    const auto rt_pt = rt.estimate_morph_stall("bagel", 1024, 0.0, false, bagel_exp, 11.04, 1093.0, 11.41);
    MS_CHECK(rt_pt.from_atlas && std::abs(rt_pt.exposed_stall_ms - 194.30) < 0.05);
}

void test_gpu_wait_queue_scheduler() {
    using namespace morphserve::control;

    // 1. FCFS mode strictly follows enqueue order.
    GpuWaitQueueScheduler fcfs_sched(GpuQueuePolicy{"fcfs", 6000.0, 3});
    std::vector<GpuQueueWaiter> q_fcfs = {
        {1, 100.0, 8LL * kGiB, 9000.0, 50000.0, 1, 0},
        {2, 110.0, 1LL * kGiB, 2000.0, 5000.0, 1, 0},
    };
    const auto s_fcfs = fcfs_sched.select_and_pop(q_fcfs, 120.0, 4LL * kGiB);
    MS_CHECK(s_fcfs.has_value() && s_fcfs->waiter_id == 1 && !s_fcfs->reordered);

    // 2. Memory+Slack mode skips memory-exceeding FIFO head to run fitting request (0-OOM bypass).
    GpuWaitQueueScheduler ms_sched(GpuQueuePolicy{"memory_slack", 6000.0, 2});
    std::vector<GpuQueueWaiter> q_ms = {
        {10, 100.0, 8LL * kGiB, 9000.0, 60000.0, 1, 0},  // does NOT fit in 4 GiB
        {11, 110.0, 2LL * kGiB, 4000.0, 20000.0, 1, 0},  // fits, looser slack
        {12, 120.0, 1LL * kGiB, 3000.0, 6000.0, 1, 0},   // fits, tightest slack
    };
    const auto sel1 = ms_sched.select_and_pop(q_ms, 200.0, 4LL * kGiB);
    MS_CHECK(sel1.has_value() && sel1->waiter_id == 12 && sel1->reordered && sel1->memory_bypass);
    MS_CHECK(ms_sched.stats().memory_bypasses_total == 1);
    // Older waiters 10 & 11 had bypass_count incremented.
    MS_CHECK(q_ms[0].waiter_id == 10 && q_ms[0].bypass_count == 1);
    MS_CHECK(q_ms[1].waiter_id == 11 && q_ms[1].bypass_count == 1);

    // Next dispatch: waiter 11 fits while 10 doesn't -> bypasses 10 a second time (bypass_count == 2 == max_bypasses).
    const auto sel2 = ms_sched.select_and_pop(q_ms, 300.0, 4LL * kGiB);
    MS_CHECK(sel2.has_value() && sel2->waiter_id == 11 && sel2->memory_bypass);
    MS_CHECK(q_ms.size() == 1 && q_ms[0].waiter_id == 10 && q_ms[0].bypass_count == 2);

    // Anti-starvation: add a new small waiter 13; waiter 10 hit max_bypasses=2 -> MUST be promoted!
    q_ms.push_back({13, 310.0, 1LL * kGiB, 1000.0, 2000.0, 1, 0});
    const auto sel3 = ms_sched.select_and_pop(q_ms, 320.0, 4LL * kGiB);
    MS_CHECK(sel3.has_value() && sel3->waiter_id == 10 && sel3->starvation_promoted);
    MS_CHECK(ms_sched.stats().starvation_promotions_total == 1);

    // Deadlock-free fallback when NO waiter fits live_free_mem_bytes: picks smallest footprint.
    std::vector<GpuQueueWaiter> q_tight = {
        {20, 100.0, 10LL * kGiB, 5000.0, 20000.0, 1, 0},
        {21, 110.0, 5LL * kGiB, 5000.0, 20000.0, 1, 0},
    };
    const auto sel_fb = ms_sched.select_and_pop(q_tight, 120.0, 1LL * kGiB);
    MS_CHECK(sel_fb.has_value() && sel_fb->waiter_id == 21);

    // Domino-free Feasible-Slack EDF + SRPT fallback: already-expired heavy 1024^2 waiter MUST NOT
    // preempt an SLO-feasible 512^2 waiter, and among expired waiters shorter work runs first (SRPT).
    GpuWaitQueueScheduler dom_sched(GpuQueuePolicy{"memory_slack", 45000.0, 5});
    std::vector<GpuQueueWaiter> q_dom = {
        {30, 100.0, 2LL * kGiB, 24000.0, 10000.0, 1, 0},  // already expired (slack = -19000), heavy
        {31, 110.0, 1LL * kGiB, 5000.0, 12000.0, 1, 0},   // feasible (slack = +2000)
        {32, 120.0, 1LL * kGiB, 4000.0, 6000.0, 1, 0},    // already expired (slack = -3000), short
    };
    const auto d1 = dom_sched.select_and_pop(q_dom, 5000.0, 8LL * kGiB);
    MS_CHECK(d1.has_value() && d1->waiter_id == 31);
    const auto d2 = dom_sched.select_and_pop(q_dom, 5000.0, 8LL * kGiB);
    MS_CHECK(d2.has_value() && d2->waiter_id == 32);
    const auto d3 = dom_sched.select_and_pop(q_dom, 5000.0, 8LL * kGiB);
    MS_CHECK(d3.has_value() && d3->waiter_id == 30);

    // Causal Moore-Hodgson Current-Turn SRPT + Joint EDF-Feasibility Admission (zero future-turn lookahead):
    // 1. Under overload (`all_edf_feasible == false`): shortest current-turn `est_exec_ms` (SRPT) runs FIRST,
    //    tie-breaking by tightest feasible slack, then FIFO `enqueue_ms`.
    // 2. Under non-overload (`all_edf_feasible == true`): EDF dispatches tightest deadline first so ALL finish on time!
    // 3. Bucket 0 (intact) > Bucket 1 (prior turn missed, EDF) > Bucket 2 (expired, SRPT).
    GpuWaitQueueScheduler sess_sched(GpuQueuePolicy{"memory_slack", 120000.0, 16});
    std::vector<GpuQueueWaiter> q_overload = {
        {40, 100.0, 1LL * kGiB, 5000.0, 11000.0, 1, 0, false},  // Bucket 1: feasible slack=+1000, prior missed
        {41, 110.0, 1LL * kGiB, 7000.0, 13000.0, 1, 0, true},   // Bucket 0: heavy 7s, tight deadline (slack=+1000)
        {44, 115.0, 1LL * kGiB, 4000.0, 11500.0, 1, 0, true},   // Bucket 0: short 4s, slack=+2500 -> EDF 4000+7000=11000 > 13000? wait 5000+4000+7000=16000 > 13000 (OVERLOAD!)
        {42, 120.0, 1LL * kGiB, 7100.0, 26000.0, 1, 0, true},   // Bucket 0: heavy 1024px 7.1s, loose slack
        {43, 130.0, 1LL * kGiB, 3000.0, 6000.0, 1, 0, true},    // Bucket 2: expired slack=-2000
    };
    const auto s0 = sess_sched.select_and_pop(q_overload, 5000.0, 8LL * kGiB);
    MS_CHECK(s0.has_value() && s0->waiter_id == 44);  // Overload -> pure current-turn SRPT picks shortest (4s)!
    const auto s1 = sess_sched.select_and_pop(q_overload, 5000.0, 8LL * kGiB);
    MS_CHECK(s1.has_value() && s1->waiter_id == 41);  // Remaining {41, 42} jointly EDF-feasible (5000+7000<=13000, +7100<=26000) -> EDF picks 41!
    const auto s2 = sess_sched.select_and_pop(q_overload, 5000.0, 8LL * kGiB);
    MS_CHECK(s2.has_value() && s2->waiter_id == 42);
    const auto s3 = sess_sched.select_and_pop(q_overload, 5000.0, 8LL * kGiB);
    MS_CHECK(s3.has_value() && s3->waiter_id == 40);
    const auto s4 = sess_sched.select_and_pop(q_overload, 5000.0, 8LL * kGiB);
    MS_CHECK(s4.has_value() && s4->waiter_id == 43);

    // 3-waiter overload anti-chasing: two heavy jobs (51, 52) cannot both meet their deadlines ->
    // EDF is jointly infeasible -> pure causal SRPT banks short 512px turn 53 (3s) immediately!
    std::vector<GpuQueueWaiter> q_chase = {
        {51, 100.0, 1LL * kGiB, 5000.0, 11000.0, 1, 0, true},   // EDF: 5000+5000=10000 <= 11000
        {52, 110.0, 1LL * kGiB, 5000.0, 12000.0, 1, 0, true},   // EDF: 10000+5000=15000 > 12000 (OVERLOAD!)
        {53, 120.0, 1LL * kGiB, 3000.0, 22000.0, 1, 0, true},   // shortest current turn (3s) -> MUST win!
    };
    const auto sc0 = sess_sched.select_and_pop(q_chase, 5000.0, 8LL * kGiB);
    MS_CHECK(sc0.has_value() && sc0->waiter_id == 53);

    // Under overload with equal current-turn exec_ms, tighter feasible slack wins cleanly:
    std::vector<GpuQueueWaiter> q_tie = {
        {61, 100.0, 1LL * kGiB, 4000.0, 12000.0, 1, 0, true},   // slack=+3000
        {62, 110.0, 1LL * kGiB, 4000.0, 10500.0, 1, 0, true},   // slack=+1500 (tighter!)
        {63, 120.0, 1LL * kGiB, 18000.0, 40000.0, 1, 0, true},  // heavy 1024px (18s) -> causes EDF overload
    };
    const auto sr0 = sess_sched.select_and_pop(q_tie, 5000.0, 8LL * kGiB);
    MS_CHECK(sr0.has_value() && sr0->waiter_id == 62);

    // Anti-priority-inversion & expired-bypass guard:
    //   1. An already-expired `op_priority=1` DiT waiter (`slack < 0`) with `bypass_count >= max_bypasses`
    //      must NOT trigger bypass starvation promotion ahead of a fresh feasible DiT turn before `max_wait_aging_ms`.
    //   2. A starving `op_priority=1` DiT waiter must NOT jump ahead of a fitting feasible `op_priority=0` AR waiter
    //      before `2 * max_wait_aging_ms`, while `>= 2 * max_wait_aging_ms` still guarantees starvation freedom.
    GpuWaitQueueScheduler guard_sched(GpuQueuePolicy{"memory_slack", 45000.0, 5});
    std::vector<GpuQueueWaiter> q_exp = {
        {70, 1000.0, 1LL * kGiB, 7000.0, 10000.0, 1, 6, false},  // expired at now=15000 (slack=-12000), 6 bypasses, waited=14s < 45s
        {71, 14000.0, 1LL * kGiB, 2500.0, 21500.0, 1, 0, true},  // fresh feasible (slack=+4000)
    };
    const auto g_exp = guard_sched.select_and_pop(q_exp, 15000.0, 8LL * kGiB);
    MS_CHECK(g_exp.has_value() && g_exp->waiter_id == 71 && !g_exp->starvation_promoted);

    std::vector<GpuQueueWaiter> q_ar_guard = {
        {72, 1000.0, 1LL * kGiB, 7000.0, 80000.0, 1, 6, true},   // starving feasible DiT (`op_priority=1`, waited=50s >= 45s)
        {73, 50500.0, 0, 500.0, 52000.0, 0, 0, true},            // fresh feasible AR (`op_priority=0`)
    };
    const auto g_ar = guard_sched.select_and_pop(q_ar_guard, 51000.0, 8LL * kGiB);
    MS_CHECK(g_ar.has_value() && g_ar->waiter_id == 73);
    // Already-expired DiT at 1x aging (waited=50s >= 45s, < 90s) MUST NOT kill a fresh feasible Bucket-0 DiT!
    std::vector<GpuQueueWaiter> q_exp_age = {
        {76, 1000.0, 1LL * kGiB, 7000.0, 15000.0, 1, 6, false},   // expired (slack < 0), waited=50s >= 45s, < 90s
        {77, 50500.0, 1LL * kGiB, 2500.0, 58000.0, 1, 0, true},   // fresh feasible Bucket-0 DiT
    };
    const auto g_exp_age = guard_sched.select_and_pop(q_exp_age, 51000.0, 8LL * kGiB);
    MS_CHECK(g_exp_age.has_value() && g_exp_age->waiter_id == 77 && !g_exp_age->starvation_promoted);
    // At hard 2x aging bound (waited=91s >= 90s), unconditional promotion fires even with AR/fresh DiT present.
    std::vector<GpuQueueWaiter> q_hard = {
        {74, 1000.0, 1LL * kGiB, 7000.0, 10000.0, 1, 6, false},  // waited=91s >= 2*45s
        {75, 91500.0, 0, 500.0, 93000.0, 0, 0, true},
    };
    const auto g_hard = guard_sched.select_and_pop(q_hard, 92000.0, 8LL * kGiB);
    MS_CHECK(g_hard.has_value() && g_hard->waiter_id == 74 && g_hard->starvation_promoted);

    // Fix A3: Early bypass-count anti-starvation (before `max_wait_aging_ms`) MUST NOT let a heavy 1024px waiter
    // (19.1s) murder a shorter feasible 512px waiter (5.0s, 12.4s SLO under tight k_dit=2.5), while still
    // promoting once shorter waiters have slack to absorb it OR once `max_wait_aging_ms` expires.
    std::vector<GpuQueueWaiter> q_tight_byp = {
        {78, 1000.0, 1LL * kGiB, 19100.0, 48700.0, 1, 6, true},  // heavy 1024px, waited=20s < 45s, feasible (slack=+8.6s)
        {79, 20000.0, 1LL * kGiB, 5000.0, 32400.0, 1, 0, true},  // fresh 512px (now=21s: 21+19.1+5=45.1s > 32.4s!)
    };
    const auto g_tb = guard_sched.select_and_pop(q_tight_byp, 21000.0, 8LL * kGiB);
    MS_CHECK(g_tb.has_value() && g_tb->waiter_id == 79 && !g_tb->starvation_promoted);
    std::vector<GpuQueueWaiter> q_loose_byp = {
        {80, 1000.0, 1LL * kGiB, 19100.0, 68700.0, 1, 6, true},  // heavy 1024px, bypasses=6
        {81, 20000.0, 1LL * kGiB, 5000.0, 50000.0, 1, 0, true},  // loose 512px (21+19.1+5=45.1s <= 50.0s!)
    };
    const auto g_lb = guard_sched.select_and_pop(q_loose_byp, 21000.0, 8LL * kGiB);
    MS_CHECK(g_lb.has_value() && g_lb->waiter_id == 80 && g_lb->starvation_promoted);

    // `!fits_mem` 2x bypass buffer under production `max_bypasses >= 4`:
    //   - At 6 bypasses (>= 5, < 10), a `!fits_mem` heavy 1024px waiter that would kill a fitting feasible
    //     512px waiter holds off; once it reaches 10 bypasses (`2 * max_bypasses`), it promotes to reclaim HBM.
    std::vector<GpuQueueWaiter> q_nf_buf = {
        {82, 1000.0, 12LL * kGiB, 19100.0, 48700.0, 1, 6, true},
        {83, 20000.0, 1LL * kGiB, 5000.0, 32400.0, 1, 0, true},
    };
    const auto g_nfb1 = guard_sched.select_and_pop(q_nf_buf, 21000.0, 8LL * kGiB);
    MS_CHECK(g_nfb1.has_value() && g_nfb1->waiter_id == 83 && !g_nfb1->starvation_promoted);
    std::vector<GpuQueueWaiter> q_nf_prom = {
        {84, 1000.0, 12LL * kGiB, 19100.0, 48700.0, 1, 10, true},
        {85, 20000.0, 1LL * kGiB, 5000.0, 32400.0, 1, 0, true},
    };
    const auto g_nfb2 = guard_sched.select_and_pop(q_nf_prom, 21000.0, 8LL * kGiB);
    MS_CHECK(g_nfb2.has_value() && g_nfb2->waiter_id == 84 && g_nfb2->starvation_promoted);

    // Causal `completed_turns` tie-break within equal SRPT duration tier under overload:
    //   - Waiter 86 (`turn_0`, `completed_turns=0`, tighter slack=+2.0s) vs Waiter 87 (`turn_3`,
    //     `completed_turns=3`, slack=+4.0s), both 5000ms `512^2` DiT turns under overload with heavy 88:
    //     Waiter 87 (`completed_turns=3`) wins to lock in Session SLO while shorter 3000ms still beats 5000ms.
    std::vector<GpuQueueWaiter> q_causal_fin = {
        {86, 100.0, 1LL * kGiB, 5000.0, 12000.0, 1, 0, true, /*completed_turns=*/0},
        {87, 110.0, 1LL * kGiB, 5000.0, 14000.0, 1, 0, true, /*completed_turns=*/3},
        {88, 120.0, 1LL * kGiB, 19000.0, 28000.0, 1, 0, true, /*completed_turns=*/3},
    };
    const auto g_cf = sess_sched.select_and_pop(q_causal_fin, 5000.0, 8LL * kGiB);
    MS_CHECK(g_cf.has_value() && g_cf->waiter_id == 87);

    // JSON roundtrip & backward-compatible defaults for session_slo_intact (no remaining_turns oracle field).
    const auto rt_j = GpuQueueWaiter{99, 10.0, 2LL * kGiB, 100.0, 500.0, 1, 0, false}.to_json();
    MS_CHECK(!rt_j.contains("remaining_turns"));
    const GpuQueueWaiter w_rt = GpuQueueWaiter::from_json(rt_j);
    MS_CHECK(w_rt.session_slo_intact == false);
    const GpuQueueWaiter w_legacy = GpuQueueWaiter::from_json(nlohmann::json{{"waiter_id", 7}});
    MS_CHECK(w_legacy.session_slo_intact == true);
}

void test_symmetric_feasible_wait_and_honest_path_b_accounting() {
    using namespace morphserve::control;

    // 1. Symmetric `feasible_queue_wait_ms` visibility across ALL baselines (not gated to `dual_path`):
    // GPU 0 has higher raw `queue_wait_ms` (9000ms) due to expired tail work, but LOWER feasible wait (100ms),
    // while GPU 1 has lower raw `queue_wait_ms` (4000ms) consisting entirely of feasible work (4000ms).
    // Both `monolithic_dp` and `prism_tetriserve_coloc` MUST pick GPU 0 when `session_slo_intact=true`.
    for (const char* preset : {"monolithic_dp", "prism_tetriserve_coloc"}) {
        const PolicyConfig pol = PolicyConfig::from_preset(preset, 2);
        const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
        DualPathMorphRouter router(topo);
        router.init_workers(
            2,
            [&](int r) { return pol.role_of(r); },
            pol.initial_alphas,
            {{0, 16 * kGiB}, {1, 16 * kGiB}});
        router.set_worker_state_fields(0, 1.0, 60000.0, 0, 16 * kGiB, 1);
        router.set_worker_state_fields(1, 1.0, 20000.0, 0, 16 * kGiB, 1);
        const std::map<int, double> feas_q = {{0, 1000.0}, {1, 15000.0}};
        const std::map<int, bool> both_busy = {{0, true}, {1, true}};
        const int chosen = router.select_initial_gpu(
            2,
            pol.routing_mode,
            pol.preemption_mode,
            pol.static_und_ranks,
            "dit_t2i",
            nullptr,
            both_busy,
            {},
            {},
            4,
            pol.cptg_architecture(),
            feas_q,
            {});
        MS_CHECK(chosen == 0);
    }

    // 2. Honest `path_b_morphs` vs `path_b_weight_morphs` vs `path_b_local_hot` aggregation in report JSON.
    const PolicyConfig pol_ms = PolicyConfig::from_preset("morphserve", 2);
    const nlohmann::json outcomes = nlohmann::json::array({
        {
            {"session_id", "s_weight"},
            {"quadrant", "interleaved_co_creation"},
            {"status", "ok"},
            {"e2e_ms", 12000.0},
            {"active_jct_ms", 12000.0},
            {"ar_slo_met", true},
            {"dit_slo_met", true},
            {"joint_slo_met", true},
            {"path_a_ships", 0},
            {"path_b_morphs", 2},
            {"path_b_weight_morphs", 2},
            {"path_b_local_hot", 1},
            {"arrival_offset_s", 1.0},
        },
        {
            {"session_id", "s_hot"},
            {"quadrant", "interleaved_co_creation"},
            {"status", "ok"},
            {"e2e_ms", 10000.0},
            {"active_jct_ms", 10000.0},
            {"ar_slo_met", true},
            {"dit_slo_met", true},
            {"joint_slo_met", true},
            {"path_a_ships", 0},
            {"path_b_morphs", 0},
            {"path_b_weight_morphs", 0},
            {"path_b_local_hot", 3},
            {"arrival_offset_s", 2.0},
        },
    });
    const auto rep = MorphControlEngine::aggregate_cluster_run_report(
        pol_ms, "honest_morph_unit", 0.5, 10.0, 0.0, outcomes, nlohmann::json::array());
    MS_CHECK(rep.at("path_b_morphs").get<int>() == 2);
    MS_CHECK(rep.at("path_b_weight_morphs").get<int>() == 2);
    MS_CHECK(rep.at("path_b_local_hot").get<int>() == 4);
}

void test_commit1_edf_width_router_active_dit_atlas_and_swap_telemetry() {
    using namespace morphserve::control;

    // 1. `ADOPT-4`: Batch-width-aware `PreemptEdfController`.
    PreemptEdfController edf(28, 101.4, 12.0, 10.5, 51.0, 8);
    MS_CHECK(edf.predicted_ar_step_ms(1) < edf.predicted_ar_step_ms(8));
    const int k_b1 = edf.compute_adaptive_chunk_layers(-1.0, 1);
    const int k_b8 = edf.compute_adaptive_chunk_layers(-1.0, 8);
    MS_CHECK(k_b8 < k_b1);
    for (int i = 0; i < 6; ++i) edf.record_ar_batch_sample_width(72.0, 4);
    MS_CHECK(edf.ema_ar_per_extra_ms() > 4.5);
    MS_CHECK(edf.predicted_ar_step_ms(4) > 65.0);
    MS_CHECK(edf.predicted_ar_step_ms(1) < 58.0);
    const double dls[3] = {10.055, 10.090, 10.095};
    std::vector<size_t> due;
    std::vector<size_t> deferred;
    edf.select_edf_microbatch(10.0, dls, 3, false, due, deferred);
    MS_CHECK(due.size() == 1 && due[0] == 0 && deferred.size() == 2);

    // 2. `ADOPT-5` 3-tier `dit_crit` (0/1/2) + `ADOPT-10b` `set_active_dit`.
    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
    DualPathMorphRouter router(
        topo, nullptr, default_operator_profile(), std::nullopt, 12.0, 0.90, true, true, 128LL * kMiB, "atlas_3d");
    router.init_workers(
        3, [](int) { return "hybrid"; }, {{0, 1.0}, {1, 1.0}, {2, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}});
    const int pick_crit = router.select_initial_gpu(
        2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
        {{0, true}, {1, true}}, {{0, 1}, {1, 1}}, {{0, 0}, {1, 0}}, 4, "tight_mot", {}, {{0, 2}, {1, 1}});
    MS_CHECK(pick_crit == 1);

    router.set_worker_state_fields(0, 1.0, 5000.0, 0, 16 * kGiB, 1);
    router.set_colocated_ar_count(0, 2);
    CPTGRequestSpec req512;
    req512.req_id = "r_act";
    req512.src_gpu = 0;
    req512.resolution = 512;
    req512.dit_step1_ms = 280.0;
    req512.dit_total_steps = 20;
    router.set_active_dit(0, 512, 4000.0);
    const double cost_running_512 = router.evaluate_path_b_morph_ms(req512, router.get_worker_state(0), 0.0).first;
    router.set_active_dit(0, 1024, 4000.0);
    const auto ws_1024 = router.get_worker_state(0);
    const double cost_running_1024 = router.evaluate_path_b_morph_ms(req512, ws_1024, 0.0).first;
    MS_CHECK(ws_1024.active_dit_resolution == 1024);
    MS_CHECK(cost_running_1024 != cost_running_512);

    // 3. `ADOPT-10b` additive BW-drift scaling in `PerformanceAtlas::estimate_morph_stall`.
    const auto atlas = PerformanceAtlas::a100_default();
    const auto est_slow = atlas.estimate_morph_stall("bagel", 512, 0.5, false, 12446LL * kMiB, 7.0, 287.0, 11.41);
    MS_CHECK(est_slow.exposed_stall_ms >= 0.0 && est_slow.exposed_stall_ms <= est_slow.raw_h2d_ms + 1e-6);

    // 4. `ADOPT-9` real `kv_swap_in_mean_ms` / `kv_swap_in_p95_ms` aggregation in `MorphControlEngine`.
    const PolicyConfig pol_ms = PolicyConfig::from_preset("morphserve", 2);
    const nlohmann::json w_stats = nlohmann::json::array({
        {
            {"kv_host_swap_outs", 28},
            {"kv_host_swap_ins", 28},
            {"kv_host_swap_sessions", 1},
            {"kv_host_swap_regions", 28},
            {"vmm_stats", {{"kv_swap_in_sessions_total", 2}, {"kv_swap_in_us_total", 30000.0}, {"kv_swap_in_p95_us", 18500.0}}},
        },
        {
            {"kv_host_swap_outs", 56},
            {"kv_host_swap_ins", 56},
            {"kv_host_swap_sessions", 2},
            {"kv_host_swap_regions", 56},
            {"vmm_stats", {{"kv_swap_in_sessions_total", 3}, {"kv_swap_in_us_total", 70000.0}, {"kv_swap_in_p95_us", 26000.0}}},
        },
    });
    const auto rep_sw = MorphControlEngine::aggregate_cluster_run_report(
        pol_ms, "swap_telemetry_unit", 0.5, 10.0, 0.0, nlohmann::json::array(), w_stats);
    MS_CHECK(std::abs(rep_sw.at("kv_swap_in_mean_ms").get<double>() - 20.0) < 1e-6);
    MS_CHECK(std::abs(rep_sw.at("kv_swap_in_p95_ms").get<double>() - 26.0) < 1e-6);
    MS_CHECK(rep_sw.at("kv_host_swap_sessions").get<int>() == 3);
    MS_CHECK(rep_sw.at("kv_host_swap_regions").get<int>() == 84);
}

void test_innov4_session_utility_queue_scheduler() {
    using namespace morphserve::control;

    GpuQueueWaiter w_json;
    w_json.waiter_id = 42;
    w_json.completed_turns = 3;
    w_json.sunk_compute_ms = 22500.0;
    w_json.state_bytes = 512LL * kMiB;
    w_json.src_gpu = 2;
    const auto parsed = GpuQueueWaiter::from_json(w_json.to_json());
    MS_CHECK(parsed.completed_turns == 3);
    MS_CHECK(std::abs(parsed.sunk_compute_ms - 22500.0) < 1e-6);
    MS_CHECK(parsed.state_bytes == 512LL * kMiB);
    MS_CHECK(parsed.src_gpu == 2);

    auto make_overload_waiters = []() {
        GpuQueueWaiter turn0_512;
        turn0_512.waiter_id = 1;
        turn0_512.enqueue_ms = 100.0;
        turn0_512.est_exec_ms = 3500.0;
        turn0_512.slo_deadline_ms = 6000.0;
        turn0_512.session_slo_intact = true;
        turn0_512.completed_turns = 0;
        turn0_512.sunk_compute_ms = 0.0;

        GpuQueueWaiter turn3_1024;
        turn3_1024.waiter_id = 2;
        turn3_1024.enqueue_ms = 120.0;
        turn3_1024.est_exec_ms = 18000.0;
        turn3_1024.slo_deadline_ms = 20000.0;
        turn3_1024.session_slo_intact = true;
        turn3_1024.completed_turns = 3;
        turn3_1024.sunk_compute_ms = 30000.0;
        return std::vector<GpuQueueWaiter>{turn0_512, turn3_1024};
    };

    {
        GpuQueuePolicy pol;
        pol.mode = "memory_slack";
        GpuWaitQueueScheduler sched(pol);
        auto ws = make_overload_waiters();
        const auto sel = sched.peek_next(ws, 150.0, 16LL * kGiB);
        MS_CHECK(sel.has_value() && sel->waiter_id == 1);
    }
    {
        GpuQueuePolicy pol;
        pol.mode = "session_utility";
        GpuWaitQueueScheduler sched(pol);
        auto ws = make_overload_waiters();
        const auto sel = sched.peek_next(ws, 150.0, 16LL * kGiB);
        MS_CHECK(sel.has_value() && sel->waiter_id == 2);

        ws[1].completed_turns = 0;
        ws[1].sunk_compute_ms = 0.0;
        const auto sel_t0 = sched.peek_next(ws, 150.0, 16LL * kGiB);
        MS_CHECK(sel_t0.has_value() && sel_t0->waiter_id == 1);

        ws[1].completed_turns = 3;
        ws[1].sunk_compute_ms = 30000.0;
        ws[1].slo_deadline_ms = 30000.0;
        const auto sel_edf = sched.peek_next(ws, 150.0, 16LL * kGiB);
        MS_CHECK(sel_edf.has_value() && sel_edf->waiter_id == 1);
    }
}

void test_innov5_soft_role_affinity_clustering() {
    using namespace morphserve::control;

    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
    DualPathMorphRouter router(topo);
    router.init_workers(
        4, [](int) { return "hybrid"; }, {{0, 0.0}, {1, 1.0}, {2, 0.0}, {3, 1.0}},
        {{0, 12 * kGiB}, {1, 12 * kGiB}, {2, 12 * kGiB}, {3, 12 * kGiB}});
    router.set_soft_roles({{0, "vlm"}, {1, "dec"}, {2, "vlm"}, {3, "dec"}});
    MS_CHECK(router.get_worker_state(0).soft_role == "vlm");
    MS_CHECK(router.get_worker_state(1).soft_role == "dec");

    router.set_worker_state_fields(0, std::nullopt, 1500.0, std::nullopt, std::nullopt, std::nullopt);
    router.set_worker_state_fields(2, std::nullopt, 1800.0, std::nullopt, std::nullopt, std::nullopt);
    const int pick_vlm = router.select_initial_gpu(
        4, "dual_path", "non_preemptive", {}, "dit_t2i", nullptr,
        {{0, true}, {1, false}, {2, true}, {3, false}}, {}, {}, 4, "bridge_mllm_dit");
    MS_CHECK(pick_vlm == 0);

    router.set_worker_state_fields(0, std::nullopt, 6000.0, std::nullopt, std::nullopt, std::nullopt);
    router.set_worker_state_fields(2, std::nullopt, 6500.0, std::nullopt, std::nullopt, std::nullopt);
    const int pick_spill = router.select_initial_gpu(
        4, "dual_path", "non_preemptive", {}, "dit_t2i", nullptr,
        {{0, true}, {1, false}, {2, true}, {3, false}}, {}, {}, 4, "bridge_mllm_dit");
    MS_CHECK(pick_spill == 1 || pick_spill == 3);

    router.set_worker_state_fields(0, 1.0, 0.0, std::nullopt, std::nullopt, std::nullopt);
    router.set_worker_state_fields(1, 1.0, 200.0, std::nullopt, std::nullopt, std::nullopt);
    router.set_worker_state_fields(2, 1.0, 0.0, std::nullopt, std::nullopt, std::nullopt);
    router.set_worker_state_fields(3, 1.0, 500.0, std::nullopt, std::nullopt, std::nullopt);
    CPTGRequestSpec req_bridge;
    req_bridge.req_id = "bridge_soft";
    req_bridge.src_gpu = 0;
    req_bridge.architecture = "bridge_mllm_dit";
    req_bridge.model_family = "internvl_u";
    req_bridge.bridge_bytes = 512LL * 1024LL;
    req_bridge.dit_step1_ms = 220.0;
    req_bridge.dit_total_steps = 20;
    const auto dec = router.decide(req_bridge);
    MS_CHECK(dec.path == "state_ship" && dec.dst_gpu == 1);
}

void test_wp1_bagel_budget_report_aggregator_and_dit_reassign() {
    using namespace morphserve::control;

    // 1. BAGEL budget planning parity in `WorkerBudgetPlanner`.
    MS_CHECK(std::abs(WorkerBudgetPlanner::bagel_quota_cuda_reserve_mib(1, false) - 1152.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::bagel_quota_cuda_reserve_mib(1, true) - 1216.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::bagel_quota_cuda_reserve_mib(8, false) - 1344.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::bagel_quota_cuda_reserve_mib(8, true) - 1408.0) < 1e-9);
    MS_CHECK(std::abs(WorkerBudgetPlanner::bagel_quota_cuda_reserve_mib(16, true) - 1664.0) < 1e-9);

    const auto bag32 = WorkerBudgetPlanner::compute_bagel_quota_overrides("morphserve", 8, 32.0);
    MS_CHECK(bag32.at("overrides").at("super_pool_mib").get<int>() == 12544);
    MS_CHECK(bag32.at("overrides").at("fine_kv_pool_mib").get<int>() == 512);
    MS_CHECK(bag32.at("overrides").at("allow_vmm_overflow").get<bool>() == false);
    MS_CHECK(std::abs(bag32.at("budget").at("cuda_nccl_reserve_mib").get<double>() - 1408.0) < 1e-6);
    MS_CHECK(std::abs(bag32.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 18304.0) < 1e-6);

    const auto bag35 = WorkerBudgetPlanner::compute_bagel_quota_overrides("morphserve", 8, 35.0);
    MS_CHECK(bag35.at("overrides").at("fine_kv_pool_mib").get<int>() == 1920);
    MS_CHECK(std::abs(bag35.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 19968.0) < 1e-6);

    const auto bag_prism = WorkerBudgetPlanner::compute_bagel_quota_overrides("prism_tetriserve_coloc", 8, 34.0);
    MS_CHECK(bag_prism.at("overrides").at("super_pool_mib").get<int>() == 0);
    MS_CHECK(bag_prism.at("overrides").at("fine_kv_pool_mib").get<int>() == 1024);
    MS_CHECK(std::abs(bag_prism.at("budget").at("runtime_total_nvml_budget_mib").get<double>() - 34816.0) < 1e-6);

    const auto bag_prism35 = WorkerBudgetPlanner::compute_bagel_quota_overrides("prism_tetriserve_coloc", 8, 35.0);
    MS_CHECK(bag_prism35.at("overrides").at("super_pool_mib").get<int>() == 0);
    MS_CHECK(bag_prism35.at("overrides").at("fine_kv_pool_mib").get<int>() == 2048);
    MS_CHECK(bag_prism35.at("overrides").at("allow_vmm_overflow").get<bool>() == false);
    MS_CHECK(std::abs(bag_prism35.at("budget").at("cuda_nccl_reserve_mib").get<double>() - 1408.0) < 1e-6);
    MS_CHECK(std::abs(bag_prism35.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 32384.0) < 1e-6);
    MS_CHECK(std::abs(bag_prism35.at("budget").at("runtime_total_nvml_budget_mib").get<double>() - 35840.0) < 1e-6);

    const auto bag_graceful35 = WorkerBudgetPlanner::compute_bagel_quota_overrides("graceful_admission_coloc", 8, 35.0);
    MS_CHECK(bag_graceful35.at("overrides").at("fine_kv_pool_mib").get<int>() == 2048);
    MS_CHECK(std::abs(bag_graceful35.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 32384.0) < 1e-6);

    const auto bag_mono = WorkerBudgetPlanner::compute_bagel_quota_overrides("monolithic_dp", 8, 35.0);
    MS_CHECK(std::abs(bag_mono.at("budget").at("vmm_physical_pool_mib").get<double>() - 0.0) < 1e-6);
    MS_CHECK(std::abs(bag_mono.at("budget").at("cuda_nccl_reserve_mib").get<double>() - 1344.0) < 1e-6);
    MS_CHECK(std::abs(bag_mono.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 34496.0) < 1e-6);

    const PolicyConfig pol_bag32 = PolicyConfig::from_preset("morphserve", 8, bag32.at("overrides"));
    const auto v_bag_ok = WorkerBudgetPlanner::verify_bagel_memory_quota(
        {{"peak_pytorch_reserved_mib", 16500.0},
         {"vmm_physical_pool_mib", 13056.0},
         {"peak_nvml_used_mib", 31900.0},
         {"vmm_overflow_creates", 0}},
        pol_bag32,
        32.0);
    MS_CHECK(v_bag_ok.at("within_quota").get<bool>() == true);
    const auto v_bag_bad = WorkerBudgetPlanner::verify_bagel_memory_quota(
        {{"peak_pytorch_reserved_mib", 16500.0},
         {"vmm_physical_pool_mib", 13056.0},
         {"peak_nvml_used_mib", 34000.0},
         {"vmm_overflow_creates", 0}},
        pol_bag32,
        32.0);
    MS_CHECK(v_bag_bad.at("within_quota").get<bool>() == false);

    // 2. `ReportAggregator` direct vs `MorphControlEngine` forwarding parity.
    const PolicyConfig pol = PolicyConfig::from_preset("morphserve", 2);
    const auto slo_direct = ReportAggregator::evaluate_session_slos(pol, {150.0}, {50.0, 55.0}, {6000.0}, {512}, {20});
    const auto slo_fwd = MorphControlEngine::evaluate_session_slos(pol, {150.0}, {50.0, 55.0}, {6000.0}, {512}, {20});
    MS_CHECK(slo_direct == slo_fwd);
    MS_CHECK(slo_direct.at("joint_slo_met").get<bool>() == true);

    const nlohmann::json outs = nlohmann::json::array({
        {{"status", "ok"},
         {"arrival_offset_s", 1.0},
         {"e2e_ms", 6500.0},
         {"active_jct_ms", 6500.0},
         {"planned_turns", 1},
         {"ar_ttfts_ms", nlohmann::json::array({150.0})},
         {"ar_tpots_ms", nlohmann::json::array({50.0, 55.0})},
         {"dit_turns_ms", nlohmann::json::array({6000.0})},
         {"dit_turn_heights", nlohmann::json::array({512})},
         {"dit_turn_steps", nlohmann::json::array({20})}},
    });
    const auto rep_direct = ReportAggregator::aggregate_cluster_run_report(
        pol, "wp1_parity", 1.0, 10.0, 0.0, outs, nlohmann::json::array());
    const auto rep_fwd = MorphControlEngine::aggregate_cluster_run_report(
        pol, "wp1_parity", 1.0, 10.0, 0.0, outs, nlohmann::json::array());
    MS_CHECK(rep_direct == rep_fwd);
    MS_CHECK(rep_direct.at("vmm_fine_to_super_coalesces").get<int64_t>() == 0);

    // 2b. Native `vmm_fine_to_super_coalesces` aggregation alongside `vmm_super_to_fine_carves`
    //     (including null / negative field safety).
    const nlohmann::json wstats_coal = nlohmann::json::array({
        {{"vmm_stats", {{"super_to_fine_carves", 12}, {"fine_to_super_coalesces", 7}}}},
        {{"vmm_stats", {{"super_to_fine_carves", 5}, {"fine_to_super_coalesces", 4}}}},
        {{"vmm_fine_to_super_coalesces", 3}},
        {{"vmm_stats", {{"fine_to_super_coalesces", nullptr}}}},
        {{"vmm_stats", {{"fine_to_super_coalesces", -5}}}},
    });
    const auto rep_coal = ReportAggregator::aggregate_cluster_run_report(
        pol, "vmm_coalesce_agg", 1.0, 10.0, 0.0, outs, wstats_coal);
    MS_CHECK(rep_coal.at("vmm_super_to_fine_carves").get<int>() == 17);
    MS_CHECK(rep_coal.at("vmm_fine_to_super_coalesces").get<int64_t>() == 14);

    // 3. Explicit `reserve_dit_queue` & atomic `reassign_dit_reservation`.
    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
    DualPathMorphRouter router(topo);
    router.init_workers(
        3,
        [](int) { return "hybrid"; },
        {{0, 1.0}, {1, 1.0}, {2, 1.0}},
        {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}});

    router.reserve_dit_queue(1, 5000.0);
    router.reserve_kv_bytes(1, 400 * kMiB);
    MS_CHECK(std::abs(router.get_worker_state(1).queue_wait_ms - 5000.0) < 1e-6);
    MS_CHECK(router.get_worker_state(1).kv_free_bytes == 16 * kGiB - 400 * kMiB);

    router.reassign_dit_reservation(1, 2, 5000.0, 400 * kMiB, false);
    MS_CHECK(std::abs(router.get_worker_state(1).queue_wait_ms - 0.0) < 1e-6);
    MS_CHECK(std::abs(router.get_worker_state(2).queue_wait_ms - 5000.0) < 1e-6);
    MS_CHECK(router.get_worker_state(1).kv_free_bytes == 16 * kGiB);
    MS_CHECK(router.get_worker_state(2).kv_free_bytes == 16 * kGiB - 400 * kMiB);

    router.reassign_dit_reservation(2, 0, 5000.0, 400 * kMiB, true);
    MS_CHECK(std::abs(router.get_worker_state(2).queue_wait_ms - 0.0) < 1e-6);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 5000.0) < 1e-6);
    MS_CHECK(router.get_worker_state(2).kv_free_bytes == 16 * kGiB);
    MS_CHECK(router.get_worker_state(0).kv_free_bytes == 16 * kGiB);
    router.release_dit_reservation(0, 5000.0);
    MS_CHECK(std::abs(router.get_worker_state(0).queue_wait_ms - 0.0) < 1e-6);
}

void test_resolution_aware_ar_routing() {
    using namespace morphserve::control;

    const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();

    // (a) Backward compatibility with omitted / empty `active_dit_height`:
    //     non-DiT GPU (tier 0) beats active-DiT GPU (tier 1), and equal active-DiT GPUs
    //     tie-break via round-robin identically to legacy behavior.
    {
        DualPathMorphRouter router(topo);
        router.init_workers(
            2,
            [](int) { return "hybrid"; },
            {{0, 1.0}, {1, 1.0}},
            {{0, 16 * kGiB}, {1, 16 * kGiB}});
        const std::map<int, bool> both_busy = {{0, true}, {1, true}};
        const std::map<int, int> no_pre = {{0, 0}, {1, 0}};

        const int pick_legacy_omitted = router.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            both_busy, {{0, 1}, {1, 0}}, no_pre, 4, "tight_mot");
        MS_CHECK(pick_legacy_omitted == 1);

        const int rr_a = router.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            both_busy, {{0, 1}, {1, 1}}, no_pre, 4, "tight_mot", {}, {}, {});
        const int rr_b = router.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            both_busy, {{0, 1}, {1, 1}}, no_pre, 4, "tight_mot", {}, {}, {});
        MS_CHECK(rr_a == 0 && rr_b == 1);
    }

    // (b) Incoming `ar_only` and `cot_then_dit` pick 512^2 DiT GPU (tier 1) over 1024^2 DiT GPU (tier 2),
    //     regardless of GPU index / round-robin cursor position.
    {
        DualPathMorphRouter router(topo);
        router.init_workers(
            2,
            [](int) { return "hybrid"; },
            {{0, 1.0}, {1, 1.0}},
            {{0, 16 * kGiB}, {1, 16 * kGiB}});
        const std::map<int, bool> both_busy = {{0, true}, {1, true}};
        const std::map<int, int> both_dit = {{0, 1}, {1, 1}};
        const std::map<int, int> no_pre = {{0, 0}, {1, 0}};

        const int pick_512_gpu1 = router.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            both_busy, both_dit, no_pre, 4, "tight_mot", {}, {}, {{0, 1024}, {1, 512}});
        MS_CHECK(pick_512_gpu1 == 1);

        const int pick_cot_512_gpu1 = router.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "cot_then_dit", nullptr,
            both_busy, both_dit, no_pre, 4, "tight_mot", {}, {}, {{0, 1024}, {1, 512}});
        MS_CHECK(pick_cot_512_gpu1 == 1);

        DualPathMorphRouter router_rev(topo);
        router_rev.init_workers(
            2,
            [](int) { return "hybrid"; },
            {{0, 1.0}, {1, 1.0}},
            {{0, 16 * kGiB}, {1, 16 * kGiB}});
        // Advance rr_cursor_ to 1 (favoring GPU 1 on ties).
        MS_CHECK(
            router_rev.select_initial_gpu(
                2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
                {{0, false}, {1, false}}, {}, {}, 4, "tight_mot") == 0);
        const int pick_512_gpu0 = router_rev.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            both_busy, both_dit, no_pre, 4, "tight_mot", {}, {}, {{0, 512}, {1, 1024}});
        MS_CHECK(pick_512_gpu0 == 0);

        const int pick_768 = router_rev.select_initial_gpu(
            2, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            both_busy, both_dit, no_pre, 4, "tight_mot", {}, {}, {{0, 768}, {1, 1024}});
        MS_CHECK(pick_768 == 0);
    }

    // (c) Incoming AR picks non-DiT GPU (tier 0) over both 512^2 (tier 1) and 1024^2 (tier 2) DiT GPUs,
    //     even if `active_dit_height` contains a stale entry for the non-DiT GPU.
    {
        DualPathMorphRouter router(topo);
        router.init_workers(
            3,
            [](int) { return "hybrid"; },
            {{0, 1.0}, {1, 1.0}, {2, 1.0}},
            {{0, 16 * kGiB}, {1, 16 * kGiB}, {2, 16 * kGiB}});
        const std::map<int, bool> all_busy = {{0, true}, {1, true}, {2, true}};
        const std::map<int, int> no_pre = {{0, 0}, {1, 0}, {2, 0}};

        const int pick_non_dit = router.select_initial_gpu(
            3, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            all_busy, {{0, 1}, {1, 1}, {2, 0}}, no_pre, 4, "tight_mot", {}, {},
            {{0, 1024}, {1, 512}});
        MS_CHECK(pick_non_dit == 2);

        const int pick_non_dit_stale_h = router.select_initial_gpu(
            3, "dual_path", "layer_chunk", {}, "cot_then_dit", nullptr,
            all_busy, {{0, 1}, {1, 1}, {2, 0}}, no_pre, 4, "tight_mot", {}, {},
            {{0, 1024}, {1, 512}, {2, 1024}});
        MS_CHECK(pick_non_dit_stale_h == 2);

        const int pick_512_among_3 = router.select_initial_gpu(
            3, "dual_path", "layer_chunk", {}, "ar_only", nullptr,
            all_busy, {{0, 1}, {1, 1}, {2, 1}}, no_pre, 4, "tight_mot", {}, {},
            {{0, 1024}, {1, 512}, {2, 1024}});
        MS_CHECK(pick_512_among_3 == 1);

        // `sticky_least_loaded` baseline does NOT consume Module-2 `active_dit_height` / `active_dit_slo_critical`:
        // with rr_cursor at 2 (after picking 1), equal load across {0, 1, 2} picks GPU 2 in pure round-robin order.
        const int pick_sticky_rr = router.select_initial_gpu(
            3, "sticky_least_loaded", "step_preemptive_whole_turn", {}, "ar_only", nullptr,
            all_busy, {{0, 1}, {1, 1}, {2, 1}}, no_pre, 4, "tight_mot", {}, {{2, 2}},
            {{0, 1024}, {1, 512}, {2, 1024}});
        MS_CHECK(pick_sticky_rr == 2);
    }
}

void test_ws1_calibration_rejected_atlas_router_and_guards() {
    using namespace morphserve::control;

    // 1. Dynamic `MORPHSERVE_OP_PROFILE_JSON` loading + cache stability + clean default restoration.
    {
        ::unsetenv("MORPHSERVE_OP_PROFILE_JSON");
        const OperatorLatencyProfile& def_before = default_operator_profile();
        const double orig_512 = def_before.bagel_dit_512_step_ms;

        const std::string tmp_path = "/tmp/morphserve_test_op_prof_" + std::to_string(::getpid()) + ".json";
        {
            nlohmann::json j = def_before.to_json();
            j["bagel_dit_512_step_ms"] = 333.5;
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            ofs << j.dump();
        }
        ::setenv("MORPHSERVE_OP_PROFILE_JSON", tmp_path.c_str(), 1);
        const OperatorLatencyProfile& loaded1 = default_operator_profile();
        const OperatorLatencyProfile& loaded1_cached = default_operator_profile();
        MS_CHECK(std::abs(loaded1.bagel_dit_512_step_ms - 333.5) < 1e-6);
        MS_CHECK(&loaded1 == &loaded1_cached);

        // Modify file with different byte length so `(path, mtime_ns, size)` key changes; old reference stays valid!
        {
            nlohmann::json j = def_before.to_json();
            j["bagel_dit_512_step_ms"] = 444.25;
            j["extra_padding_for_size_change"] = "0123456789abcdef";
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            ofs << j.dump(2);
        }
        const OperatorLatencyProfile& loaded2 = default_operator_profile();
        MS_CHECK(std::abs(loaded2.bagel_dit_512_step_ms - 444.25) < 1e-6);
        MS_CHECK(std::abs(loaded1.bagel_dit_512_step_ms - 333.5) < 1e-6);  // Never erased / dangling!

        ::unsetenv("MORPHSERVE_OP_PROFILE_JSON");
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        const OperatorLatencyProfile& def_after = default_operator_profile();
        MS_CHECK(&def_after == &def_before);
        MS_CHECK(std::abs(def_after.bagel_dit_512_step_ms - orig_512) < 1e-6);
    }

    // 2. `hash_util` guards, `topology` negative world_size guard, and `ReportAggregator` `"rejected"` status.
    {
        bool threw_null_sha = false;
        try {
            (void)sha256_hex_bytes(nullptr, 4);
        } catch (const std::invalid_argument&) {
            threw_null_sha = true;
        }
        MS_CHECK(threw_null_sha);

        const double kNan = std::numeric_limits<double>::quiet_NaN();
        MS_CHECK(std::abs(percentile_raw({kNan, 10.0, 20.0}, 50.0) - 15.0) < 1e-6);
        MS_CHECK(std::abs(percentile_raw({10.0, 20.0}, -10.0) - 10.0) < 1e-6);
        MS_CHECK(std::abs(percentile_raw({10.0, 20.0}, 200.0) - 20.0) < 1e-6);

        bool threw_neg_ws = false;
        try {
            (void)ClusterTopologyProfile::from_multinode_measurements(0, 8, 19.67, 9.98, 11.5, 8.75, 10.35);
        } catch (const std::invalid_argument&) {
            threw_neg_ws = true;
        }
        MS_CHECK(threw_neg_ws);

        const PolicyConfig pol = PolicyConfig::from_preset(
            "morphserve", 4, {{"steady_window_mode", "session_trim"}, {"steady_state_trim_frac", 0.0}});
        const nlohmann::json outs = nlohmann::json::array({
            {{"status", "ok"},
             {"arrival_offset_s", 1.0},
             {"e2e_ms", 5000.0},
             {"active_jct_ms", 5000.0},
             {"planned_turns", 1},
             {"ar_ttfts_ms", nlohmann::json::array({150.0})},
             {"ar_tpots_ms", nlohmann::json::array({50.0})},
             {"ar_slo_met", true},
             {"dit_slo_met", true},
             {"joint_slo_met", true}},
            {{"status", "rejected"},
             {"arrival_offset_s", 2.0},
             {"planned_turns", 1}},
        });
        const auto rep = ReportAggregator::aggregate_cluster_run_report(
            pol, "unit_rejected", 1.0, 10.0, 0.0, outs, nlohmann::json::array());
        MS_CHECK(rep.at("rejected_sessions").get<int>() == 1);
        MS_CHECK(rep.at("steady_rejected_sessions").get<int>() == 1);
        MS_CHECK(rep.at("error_sessions").get<int>() == 0);
        MS_CHECK(rep.at("oom_sessions").get<int>() == 0);
        MS_CHECK(rep.at("status").get<std::string>() == "ok");
    }

    // 3. `PerformanceAtlas` non-BAGEL model family lookup & BAGEL fallback preservation.
    {
        PerformanceAtlas atlas = PerformanceAtlas::a100_default();
        atlas.add_morph_entry({"internvl_u", 512, 0.0, false, 600.0, 120.0, 6.0});
        atlas.add_morph_entry({"internvl_u", 512, 0.5, false, 300.0, 40.0, 3.0});

        const auto ivl_mid = atlas.estimate_morph_stall("internvl_u", 512, 0.25, false, 4500LL * kMiB, 11.04, 150.0, 6.0);
        MS_CHECK(ivl_mid.from_atlas);
        MS_CHECK(std::abs(ivl_mid.exposed_stall_ms - 80.0) < 0.5);

        // BAGEL mismatched expert size still falls back to analytical model.
        const auto bagel_mismatch = atlas.estimate_morph_stall("bagel", 512, 0.5, false, 6000LL * kMiB, 11.04, 281.0, 11.41);
        MS_CHECK(!bagel_mismatch.from_atlas);

        // Explicit per-family ref expert bytes check works cleanly for non-BAGEL families too.
        atlas.set_family_ref_expert_bytes("internvl_u", 4500LL * kMiB);
        MS_CHECK(atlas.estimate_morph_stall("internvl_u", 512, 0.25, false, 4500LL * kMiB, 11.04, 150.0, 6.0).from_atlas);
        MS_CHECK(!atlas.estimate_morph_stall("internvl_u", 512, 0.25, false, 9000LL * kMiB, 11.04, 150.0, 6.0).from_atlas);
    }

    // 4. `DualPathMorphRouter` external worker isolation & `PreemptEdfController`/`GpuWaitQueueScheduler` NaN guards.
    {
        const auto topo = ClusterTopologyProfile::a100_pcie_8gpu_default();
        DualPathMorphRouter router(topo);
        router.init_workers(
            2, [](int) { return "hybrid"; }, {{0, 1.0}, {1, 1.0}}, {{0, 16 * kGiB}, {1, 16 * kGiB}});

        std::map<int, WorkerState> ext;
        ext[0] = WorkerState{0, "hybrid", 0.0, 0.0, 0, 12 * kGiB, 1, false, 0, 0, 0.0, ""};
        ext[1] = WorkerState{1, "hybrid", 1.0, 0.0, 0, 12 * kGiB, 1, false, 0, 0, 0.0, ""};

        CPTGRequestSpec req;
        req.req_id = "ext_iso";
        req.src_gpu = 0;
        req.architecture = "tight_mot";
        req.model_family = "bagel";
        req.kv_bytes = 256 * kMiB;
        req.gen_expert_bytes = 12446LL * kMiB;
        req.resolution = 512;

        (void)router.plan_and_reserve_transition("dual_path", {}, {}, req, 3000.0, &ext, {}, false, 10.0);
        router.reserve_kv_bytes(0, 512 * kMiB, &ext);
        router.reassign_dit_reservation(1, 0, 3000.0, 256 * kMiB, false, &ext);
        router.release_kv_reservation(0, 512 * kMiB, 11 * kGiB, 1, &ext);

        // Internal router KV ledger MUST remain completely untouched!
        MS_CHECK(router.get_worker_state(0).kv_free_bytes == 16 * kGiB);
        MS_CHECK(router.get_worker_state(1).kv_free_bytes == 16 * kGiB);

        // NaN guards in PreemptEdfController & GpuWaitQueueScheduler
        const double kNan = std::numeric_limits<double>::quiet_NaN();
        PreemptEdfController edf(28, kNan, kNan, kNan, kNan, 4);
        MS_CHECK(edf.compute_adaptive_chunk_layers(kNan, 1) >= 1);
        MS_CHECK(std::isfinite(edf.record_layer_sample(kNan)));
        MS_CHECK(std::isfinite(edf.record_ar_batch_sample_width(kNan, 2)));
        const double dls[3] = {kNan, 5.0, 2.0};
        std::vector<size_t> due, def;
        edf.select_edf_microbatch(1.0, dls, 3, false, due, def);
        MS_CHECK(due.size() + def.size() == 3);

        GpuWaitQueueScheduler sched(GpuQueuePolicy{"memory_slack", 5000.0, 2});
        std::vector<GpuQueueWaiter> waiters = {
            {1, kNan, 1 * kGiB, kNan, kNan, 1, 0},
            {2, 100.0, 1 * kGiB, 1000.0, 5000.0, 1, 0},
        };
        const auto sel = sched.select_and_pop(waiters, kNan, 8 * kGiB);
        MS_CHECK(sel.has_value());
    }
}

}  // namespace

int main() {
    test_hash_util_and_operator_profile();
    test_policy_presets_and_overrides();
    test_router_seams();
    test_preempt_edf_controller();
    test_worker_budget_planner();
    test_morph_control_engine_transitions_slos_and_aggregation();
    test_performance_atlas_3d_and_fallbacks();
    test_gpu_wait_queue_scheduler();
    test_symmetric_feasible_wait_and_honest_path_b_accounting();
    test_commit1_edf_width_router_active_dit_atlas_and_swap_telemetry();
    test_innov4_session_utility_queue_scheduler();
    test_innov5_soft_role_affinity_clustering();
    test_wp1_bagel_budget_report_aggregator_and_dit_reassign();
    test_resolution_aware_ar_routing();
    test_ws1_calibration_rejected_atlas_router_and_guards();

    if (g_failures > 0) {
        std::cerr << "[FAILED] test_control_engine (" << g_failures << " checks failed)\n";
        return 1;
    }
    std::cout << "[PASS] test_control_engine\n";
    return 0;
}
