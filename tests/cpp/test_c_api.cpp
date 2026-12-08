#include "morphserve/c_api.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr size_t kMiB = 1ULL << 20;

int g_failures = 0;

void check_impl(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] " << file << ":" << line << ": " << expr << "\n";
    }
}

#define MS_CHECK(cond) check_impl(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

nlohmann::json take_json(char* raw) {
    MS_CHECK(raw != nullptr);
    if (!raw) {
        return nlohmann::json{};
    }
    const std::string s(raw);
    ms_free_cstr(raw);
    return nlohmann::json::parse(s);
}

MsVmmConfigC make_sim_vmm_cfg(size_t super_mib, size_t fine_mib, size_t super_handle_mib = 64) {
    MsVmmConfigC cfg{};
    cfg.device = 0;
    cfg.super_pool_mib = super_mib;
    cfg.fine_kv_pool_mib = fine_mib;
    cfg.super_handle_mib = super_handle_mib;
    cfg.transient_va_gib = 1;
    cfg.kv_va_gib = 1;
    cfg.allow_overflow = 0;
    cfg.simulated = 1;
    cfg.materialize_sim_va = 0;
    cfg.kv_swap_high_watermark = 0.85;
    cfg.kv_swap_low_watermark = 0.65;
    cfg.kv_swap_min_idle_s = 0.0;
    cfg.max_pool_bytes = 0;
    return cfg;
}

void test_vmm_null_guards_and_tripool_pluggable_safety() {
    MS_CHECK(ms_vmm_create(nullptr) == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    MS_CHECK(std::strlen(ms_last_error()) > 0);

    MS_CHECK(ms_vmm_kv_alloc_page(nullptr) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_vmm_kv_region_ensure(nullptr, 0, 2 * kMiB, nullptr) == 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_vmm_transient_alloc(nullptr, 4096, nullptr) == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_vmm_coalesce_fine_to_super(nullptr, 0) == 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_vmm_ensure_expert_headroom(nullptr, 0, 4096, nullptr, 0, nullptr) == 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    ms_vmm_kv_session_set_pinned(nullptr, 1, 1);

    // PyTorch `CUDAPluggableAllocator` C ABI entrypoints fail cleanly without unwinding when unbound.
    MS_CHECK(tripool_alloc(4096, 7, nullptr) == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    tripool_free(nullptr, 0, 7, nullptr);
}

void test_vmm_coalesce_oom_pinning_multi_exclude_and_headroom() {
    // 3 x 64 MiB super + 32 x 2 MiB fine = 256 MiB total physical pool
    MsVmmConfigC cfg = make_sim_vmm_cfg(192, 64, 64);
    ms_vmm_t* h = ms_vmm_create(&cfg);
    MS_CHECK(h != nullptr);
    if (!h) return;
    MS_CHECK(ms_vmm_is_simulated(h) == 1);
    MS_CHECK(ms_vmm_device(h) == 0);

    // 1. Bounded vs unbounded `ms_vmm_coalesce_fine_to_super`
    const uint64_t sid_carve = ms_vmm_kv_session_create(h);
    const int32_t rid_carve = ms_vmm_kv_region_alloc(h, 256 * kMiB, sid_carve);
    MS_CHECK(rid_carve >= 0);
    MS_CHECK(ms_vmm_kv_region_ensure(h, rid_carve, 256 * kMiB, nullptr) != 0);

    UnifiedVmmStatsC st{};
    ms_vmm_get_stats(h, &st);
    MS_CHECK(st.super_to_fine_carves == 3);
    MS_CHECK(st.super_pool_total_handles == 0);
    MS_CHECK(st.fine_pool_total_pages == 128);

    // Pool exhaustion while pinned -> structured `MS_ERR_OOM`
    ms_vmm_kv_session_set_pinned(h, sid_carve, 1);
    MS_CHECK(ms_vmm_kv_alloc_page(h) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_OOM);

    ms_vmm_scope_begin(h);
    MS_CHECK(ms_vmm_transient_alloc(h, static_cast<ssize_t>(64 * kMiB), nullptr) == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_OOM);
    MS_CHECK(ms_vmm_scope_end(h, nullptr) == 0);

    const int eid = ms_vmm_expert_register(h, 2, 64, nullptr, 0);
    MS_CHECK(eid == 0);
    MS_CHECK(ms_vmm_expert_load_layers_sync(h, eid, 0, 1) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_OOM);

    // Free carved KV -> online coalescing restores all 3 super handles immediately;
    // then verify bounded (`max_super=1`) and unbounded (`max_super=0`) explicit coalescing on a hysteresis-buffered carve.
    MS_CHECK(ms_vmm_fine_to_super_coalesces(nullptr) == 0);
    MS_CHECK(ms_vmm_kv_region_free(h, rid_carve, nullptr) == 0);
    ms_vmm_get_stats(h, &st);
    MS_CHECK(st.super_pool_total_handles == 3);
    MS_CHECK(st.fine_pool_total_pages == 32);
    MS_CHECK(ms_vmm_fine_to_super_coalesces(h) == 3);
    MS_CHECK(ms_vmm_coalesce_fine_to_super(h, 0) == 0);

    const int32_t rid_hold = ms_vmm_kv_region_alloc(h, 64 * kMiB, sid_carve);
    const int32_t rid_buf = ms_vmm_kv_region_alloc(h, 64 * kMiB, sid_carve);
    MS_CHECK(ms_vmm_kv_region_ensure(h, rid_hold, 64 * kMiB, nullptr) != 0);
    MS_CHECK(ms_vmm_kv_region_ensure(h, rid_buf, 64 * kMiB, nullptr) != 0);
    MS_CHECK(ms_vmm_kv_region_free(h, rid_buf, nullptr) == 0);  // 32 free fine < 2 * sub_pages_ -> held by hysteresis
    ms_vmm_get_stats(h, &st);
    MS_CHECK(st.super_pool_total_handles == 2);
    MS_CHECK(st.fine_pool_total_pages == 64);

    MS_CHECK(ms_vmm_coalesce_fine_to_super(h, 1) == 1);
    MS_CHECK(ms_vmm_fine_to_super_coalesces(h) == 4);
    ms_vmm_get_stats(h, &st);
    MS_CHECK(st.super_pool_total_handles == 3);
    MS_CHECK(st.fine_pool_total_pages == 32);
    MS_CHECK(ms_vmm_coalesce_fine_to_super(h, 0) == 0);
    MS_CHECK(ms_vmm_kv_region_free(h, rid_hold, nullptr) == 0);
    ms_vmm_kv_session_destroy(h, sid_carve);

    // 2. Multi-session exclusion (`reclaim_thinking_kv_bytes_multi` & `maybe_evict_watermark_multi`)
    const uint64_t s1 = ms_vmm_kv_session_create(h);
    const uint64_t s2 = ms_vmm_kv_session_create(h);
    const uint64_t s3 = ms_vmm_kv_session_create(h);
    const int32_t r1 = ms_vmm_kv_region_alloc(h, 64 * kMiB, s1);
    const int32_t r2 = ms_vmm_kv_region_alloc(h, 64 * kMiB, s2);
    const int32_t r3 = ms_vmm_kv_region_alloc(h, 64 * kMiB, s3);
    MS_CHECK(ms_vmm_kv_region_ensure(h, r1, 64 * kMiB, nullptr) != 0);
    MS_CHECK(ms_vmm_kv_region_ensure(h, r2, 64 * kMiB, nullptr) != 0);
    MS_CHECK(ms_vmm_kv_region_ensure(h, r3, 64 * kMiB, nullptr) != 0);

    const size_t valid_64m = 64 * kMiB;
    ms_vmm_kv_session_mark_thinking(h, s1, &r1, &valid_64m, 1, 0, nullptr);
    ms_vmm_kv_session_mark_thinking(h, s2, &r2, &valid_64m, 1, 0, nullptr);
    ms_vmm_kv_session_mark_thinking(h, s3, &r3, &valid_64m, 1, 0, nullptr);

    // Excluding BOTH s1 and s2 must evict ONLY s3
    const uint64_t excl_12[2] = {s1, s2};
    const size_t reclaimed = ms_vmm_reclaim_thinking_kv_bytes_multi(h, 64 * kMiB, 1, excl_12, 2, nullptr);
    MS_CHECK(reclaimed >= 64 * kMiB);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r1) == 0);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r2) == 0);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r3) == 1);

    // Restore s3, re-mark thinking, and test `maybe_evict_watermark_multi` excluding s1 and s3
    MS_CHECK(ms_vmm_kv_session_mark_active(h, s3, nullptr) == 0);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r3) == 0);
    ms_vmm_kv_session_mark_thinking(h, s3, &r3, &valid_64m, 1, 0, nullptr);

    const uint64_t excl_13[2] = {s1, s3};
    const size_t wm_evicted = ms_vmm_maybe_evict_watermark_multi(h, 1, excl_13, 2, 64 * kMiB, 0, nullptr);
    MS_CHECK(wm_evicted >= 64 * kMiB);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r1) == 0);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r2) == 1);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r3) == 0);

    // 3. `kv_session_set_pinned` + `ensure_expert_headroom`
    // Pin s1, keep s3 unpinned, exclude s3 -> s1 is protected from reclaim
    ms_vmm_kv_session_set_pinned(h, s1, 1);
    const uint64_t excl_3[1] = {s3};
    MS_CHECK(ms_vmm_reclaim_thinking_kv_bytes_multi(h, 64 * kMiB, 1, excl_3, 1, nullptr) == 0);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r1) == 0);

    // Unpin s1 -> `ensure_expert_headroom` for 2 x 64 MiB (128 MiB) reclaims s1 while excluding s3
    ms_vmm_kv_session_set_pinned(h, s1, 0);
    const size_t exp_reclaimed = ms_vmm_ensure_expert_headroom(h, eid, 128 * kMiB, excl_3, 1, nullptr);
    MS_CHECK(exp_reclaimed >= 64 * kMiB || ms_vmm_kv_free_bytes(h, 1, 0) >= 128 * kMiB);
    MS_CHECK(ms_vmm_kv_region_is_swapped(h, r3) == 0);
    MS_CHECK(ms_vmm_expert_load_layers_sync(h, eid, 0, 2) == 0);
    MS_CHECK(ms_vmm_expert_resident_count(h, eid) == 2);

    MS_CHECK(ms_vmm_kv_region_free(h, r1, nullptr) == 0);
    MS_CHECK(ms_vmm_kv_region_free(h, r2, nullptr) == 0);
    MS_CHECK(ms_vmm_kv_region_free(h, r3, nullptr) == 0);
    ms_vmm_kv_session_destroy(h, s1);
    ms_vmm_kv_session_destroy(h, s2);
    ms_vmm_kv_session_destroy(h, s3);
    MS_CHECK(ms_vmm_shutdown(h) == 0);
    ms_vmm_destroy(h);
}

void test_policy_and_sim_override_forwarding() {
    // 1. `static_2und_6gen` preset + invalid preset error code
    const auto split26 = take_json(ms_control_rpc_json(
        "policy.from_preset", R"({"policy_name":"static_2und_6gen","num_gpus":8})"));
    MS_CHECK(split26.at("policy_name").get<std::string>() == "static_2und_6gen");
    MS_CHECK(split26.at("static_und_ranks").get<std::vector<int>>() == (std::vector<int>{0, 4}));
    MS_CHECK(split26.at("static_gen_ranks").get<std::vector<int>>() == (std::vector<int>{1, 2, 3, 5, 6, 7}));

    MS_CHECK(ms_control_rpc_json("policy.from_preset", R"({"policy_name":"nonexistent_policy_xyz","num_gpus":8})") == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    MS_CHECK(ms_control_rpc_json("unknown.op", "{}") == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    // 1b. `monolithic_kv_swap` & `morphserve` presets expose `cost_model_mode`, `gpu_queue_mode`, and the 4 feature flags
    const auto mono_swap = take_json(ms_control_rpc_json(
        "policy.from_preset", R"({"policy_name":"monolithic_kv_swap","num_gpus":8})"));
    MS_CHECK(mono_swap.at("policy_name").get<std::string>() == "monolithic_kv_swap");
    MS_CHECK(mono_swap.at("use_idle_kv_swap").get<bool>() == true);
    MS_CHECK(mono_swap.at("gpu_queue_mode").get<std::string>() == "fcfs");
    MS_CHECK(mono_swap.at("batch_invariant_decode").get<bool>() == false);
    MS_CHECK(mono_swap.at("enable_work_stealing").get<bool>() == false);
    MS_CHECK(mono_swap.at("enable_speculative_loopback").get<bool>() == false);
    MS_CHECK(mono_swap.at("enable_soft_role_affinity").get<bool>() == false);
    MS_CHECK(std::fabs(mono_swap.at("cooldown_s").get<double>() - 30.0) < 1e-6);

    const auto ms_default = take_json(ms_control_rpc_json(
        "policy.from_preset", R"({"policy_name":"morphserve","num_gpus":8})"));
    MS_CHECK(ms_default.at("cost_model_mode").get<std::string>() == "atlas_3d");
    MS_CHECK(ms_default.at("gpu_queue_mode").get<std::string>() == "memory_slack");
    MS_CHECK(ms_default.at("batch_invariant_decode").get<bool>() == false);
    MS_CHECK(ms_default.at("enable_work_stealing").get<bool>() == true);
    MS_CHECK(ms_default.at("enable_speculative_loopback").get<bool>() == false);
    MS_CHECK(ms_default.at("enable_soft_role_affinity").get<bool>() == false);

    const auto ms_ov = take_json(ms_control_rpc_json(
        "policy.from_preset",
        R"({"policy_name":"morphserve","num_gpus":8,"overrides":{"batch_invariant_decode":true,"enable_work_stealing":false,"enable_speculative_loopback":true,"enable_soft_role_affinity":true}})"));
    MS_CHECK(ms_ov.at("batch_invariant_decode").get<bool>() == true);
    MS_CHECK(ms_ov.at("enable_work_stealing").get<bool>() == false);
    MS_CHECK(ms_ov.at("enable_speculative_loopback").get<bool>() == true);
    MS_CHECK(ms_ov.at("enable_soft_role_affinity").get<bool>() == true);

    // 2. `policy.ablations` (full + 12 decoupled single-mechanism LOO ablations)
    const auto ablations = take_json(ms_control_rpc_json(
        "policy.ablations", R"({"num_gpus":8,"overrides":{"slo_scale_k":2.5}})"));
    MS_CHECK(ablations.is_array() && ablations.size() == 13);
    if (ablations.size() == 13) {
        MS_CHECK(ablations[0].at("label").get<std::string>() == "full_morphserve");
        MS_CHECK(ablations[1].at("label").get<std::string>() == "no_m1_tripool_vmm");
        MS_CHECK(ablations[2].at("label").get<std::string>() == "no_m1_scoped_vae");
        MS_CHECK(ablations[3].at("label").get<std::string>() == "no_m2_dual_path");
        MS_CHECK(ablations[4].at("label").get<std::string>() == "no_m2_pacer_numa");
        MS_CHECK(ablations[5].at("label").get<std::string>() == "no_m3_cow_loopback");
        MS_CHECK(ablations[6].at("label").get<std::string>() == "no_m4_layer_chunk");
        MS_CHECK(ablations[7].at("label").get<std::string>() == "no_queue_sched");
        MS_CHECK(ablations[8].at("label").get<std::string>() == "no_work_stealing");
        MS_CHECK(ablations[9].at("label").get<std::string>() == "no_cow_only");
        MS_CHECK(ablations[10].at("label").get<std::string>() == "no_loopback_only");
        MS_CHECK(ablations[11].at("label").get<std::string>() == "no_ar_coalesce");
        MS_CHECK(ablations[12].at("label").get<std::string>() == "no_substep_preempt");
        MS_CHECK(ablations[9].at("config").at("use_cow_cfg").get<bool>() == false);
        MS_CHECK(ablations[9].at("config").at("use_gpu_loopback").get<bool>() == true);
        MS_CHECK(ablations[10].at("config").at("use_cow_cfg").get<bool>() == true);
        MS_CHECK(ablations[10].at("config").at("use_gpu_loopback").get<bool>() == false);
        MS_CHECK(ablations[11].at("config").at("max_ar_batch_size").get<int>() == 1);
        MS_CHECK(ablations[12].at("config").at("preemption_mode").get<std::string>() == "step_preemptive_whole_turn");
        MS_CHECK(ablations[12].at("config").at("gpu_queue_mode").get<std::string>() == "memory_slack");
        MS_CHECK(ablations[12].at("config").at("enable_dit_slo_preempt_guard").get<bool>() == false);
        MS_CHECK(ablations[8].at("config").at("enable_work_stealing").get<bool>() == false);
        MS_CHECK(ablations[8].at("config").at("routing_mode").get<std::string>() == "dual_path");
        MS_CHECK(std::fabs(ablations[0].at("config").at("slo_scale_k").get<double>() - 2.5) < 1e-6);
        MS_CHECK(ablations[0].at("config").at("cost_model_mode").get<std::string>() == "atlas_3d");
        MS_CHECK(ablations[0].at("config").at("enable_work_stealing").get<bool>() == true);
        MS_CHECK(ablations[0].at("config").at("enable_speculative_loopback").get<bool>() == false);
        MS_CHECK(ablations[0].at("config").at("enable_soft_role_affinity").get<bool>() == false);
        MS_CHECK(ablations[1].at("config").at("use_tripool_vmm").get<bool>() == false);
        MS_CHECK(ablations[1].at("config").at("use_scoped_vae").get<bool>() == true);
        MS_CHECK(ablations[2].at("config").at("use_scoped_vae").get<bool>() == false);
        MS_CHECK(ablations[3].at("config").at("routing_mode").get<std::string>() == "sticky_least_loaded");
        MS_CHECK(ablations[3].at("config").at("enable_work_stealing").get<bool>() == false);
        MS_CHECK(ablations[3].at("config").at("use_h2d_pacer").get<bool>() == true);
        MS_CHECK(ablations[4].at("config").at("use_h2d_pacer").get<bool>() == false);
        MS_CHECK(ablations[4].at("config").at("use_shared_numa_mirror").get<bool>() == false);
        MS_CHECK(ablations[5].at("config").at("use_module3_cow_loopback").get<bool>() == false);
        MS_CHECK(ablations[5].at("config").at("enable_speculative_loopback").get<bool>() == false);
        MS_CHECK(ablations[6].at("config").at("preemption_mode").get<std::string>() == "non_preemptive");
        MS_CHECK(ablations[7].at("config").at("gpu_queue_mode").get<std::string>() == "fcfs");
    }

    // 3. `policy.static_splits`
    const auto splits = take_json(ms_control_rpc_json("policy.static_splits", R"({"num_gpus":8})"));
    MS_CHECK(splits.is_array() && splits.size() == 4);
    if (splits.size() == 4) {
        MS_CHECK(splits[0].at("label").get<std::string>() == "morphserve_elastic");
        MS_CHECK(splits[1].at("label").get<std::string>() == "static_2und_6gen");
        MS_CHECK(splits[2].at("label").get<std::string>() == "static_4und_4gen");
        MS_CHECK(splits[3].at("label").get<std::string>() == "static_6und_2gen");
    }
    MS_CHECK(ms_control_rpc_json("policy.static_splits", R"({"num_gpus":3})") == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    // 4. `ms_mirror_info` POD query + null guards
    MsMirrorInfoC minfo{};
    MS_CHECK(ms_mirror_info(nullptr, &minfo) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    ms_mirror_t* mr = ms_mirror_create(4096, 0, "test_c_api_mr", nullptr, 0);
    MS_CHECK(mr != nullptr);
    if (mr) {
        MS_CHECK(ms_mirror_info(mr, &minfo) == 0);
        MS_CHECK(minfo.ptr != 0 && minfo.nbytes == 4096 && minfo.fd >= 0 && minfo.is_pinned == 0);
        MS_CHECK(ms_mirror_pin_cuda_ex(mr, 1) == 0);
        MS_CHECK(ms_mirror_info(mr, &minfo) == 0 && minfo.is_pinned == 1);
        ms_mirror_unpin_cuda(mr);
        ms_mirror_destroy(mr);
    }
}

void test_router_and_control_engine_c_api() {
    // 1. Default operator profile JSON
    const auto op_def = take_json(ms_control_rpc_json("topology.default_op_profile", "{}"));
    MS_CHECK(op_def.at("bagel_dit_512_step_ms").get<double>() > 0.0);
    MS_CHECK(op_def.at("internvlu_expert_bytes").get<int64_t>() > 0);

    const auto topo_j = take_json(ms_control_rpc_json("topology.a100_default", "{}"));
    const std::string topo_s = topo_j.dump();

    // Custom operator profile forwarded through `ms_router_create`
    nlohmann::json custom_op = op_def;
    custom_op["bagel_dit_512_step_ms"] = 500.0;
    custom_op["bagel_vae_512_ms"] = 300.0;
    custom_op["prep_overhead_ms"] = 100.0;
    const nlohmann::json router_opts = {{"operator_profile", custom_op}};

    const int gpus[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int groups[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    ms_pacer_t* pacer = ms_pacer_create(gpus, groups, 8, 1, "/tmp/morphserve_test_c_api_pacer");
    MS_CHECK(pacer != nullptr);

    ms_router_t* router = ms_router_create(topo_s.c_str(), pacer, router_opts.dump().c_str());
    MS_CHECK(router != nullptr);
    if (!router) {
        ms_pacer_destroy(pacer);
        return;
    }

    const nlohmann::json init_req = {
        {"num_gpus", 8},
        {"initial_alphas", {{"0", 0.25}, {"1", 1.0}, {"2", 1.0}, {"3", 1.0}, {"4", 1.0}, {"5", 1.0}, {"6", 1.0}, {"7", 1.0}}},
        {"kv_free_bytes", {{"0", 16LL * 1024 * kMiB}, {"1", 16LL * 1024 * kMiB}}},
    };
    const auto init_ws = take_json(ms_router_op_json(router, "init_workers", init_req.dump().c_str()));
    MS_CHECK(init_ws.size() == 8);

    // 2. `reserve_ar_queue` / `release_ar_queue`
    const auto before_ar = take_json(ms_router_op_json(router, "get_workers", "{}"));
    const double q0_before = before_ar.at("0").at("queue_wait_ms").get<double>();
    take_json(ms_router_op_json(router, "reserve_ar_queue", R"({"gpu_id":0,"est_ar_ms":275.0})"));
    const auto mid_ar = take_json(ms_router_op_json(router, "get_workers", "{}"));
    MS_CHECK(std::fabs(mid_ar.at("0").at("queue_wait_ms").get<double>() - (q0_before + 275.0)) < 1e-6);
    take_json(ms_router_op_json(router, "release_ar_queue", R"({"gpu_id":0,"est_ar_ms":275.0})"));
    const auto after_ar = take_json(ms_router_op_json(router, "get_workers", "{}"));
    MS_CHECK(std::fabs(after_ar.at("0").at("queue_wait_ms").get<double>() - q0_before) < 1e-6);

    // 3. `ms_ctrl_create`, `ms_ctrl_op_json`
    const auto pol_j = take_json(ms_control_rpc_json("policy.from_preset", R"({"policy_name":"morphserve","num_gpus":8})"));
    const std::string pol_s = pol_j.dump();
    ms_ctrl_t* ctrl = ms_ctrl_create(pol_s.c_str(), topo_s.c_str(), router);
    MS_CHECK(ctrl != nullptr);
    if (!ctrl) {
        ms_router_destroy(router);
        ms_pacer_destroy(pacer);
        return;
    }

    const nlohmann::json turn_req = {
        {"session_id", "sess_42"},
        {"base_ctx_id", "ctx_42"},
        {"turn_idx", 1},
        {"attempt", 0},
        {"src_gpu", 0},
        {"state_bytes", 128LL * kMiB},
        {"modality_plan", "dit_edit"},
        {"height", 512},
        {"dit_steps", 10},
        {"now_ms", 200.0},
    };
    const auto ctrl_res = take_json(ms_ctrl_op_json(ctrl, "plan_turn_transition", turn_req.dump().c_str()));
    // Custom operator profile: 10 * 500 + 300 + 100 = 5400 ms (proves `ms_router_create` parsed `operator_profile`!)
    MS_CHECK(std::fabs(ctrl_res.at("est_dit_ms").get<double>() - 5400.0) < 1e-6);
    MS_CHECK(std::fabs(ctrl_res.at("interleaved_roundtrip_gamma").get<double>() - 1.5) < 1e-6);
    take_json(ms_ctrl_op_json(ctrl, "observe_session_end", R"({"session_id":"sess_42"})"));
    MS_CHECK(take_json(ms_ctrl_op_json(ctrl, "causal_roundtrip_gamma", "{}")).at("gamma").get<double>() < 1.5);
    const int dst_gpu = ctrl_res.at("dst_gpu").get<int>();
    const auto ws_after_ctrl_res = take_json(ms_router_op_json(router, "get_workers", "{}"));
    MS_CHECK(ws_after_ctrl_res.at(std::to_string(dst_gpu)).at("queue_wait_ms").get<double>() >= 5400.0 - 1e-6);

    // Null-handle guard on `ms_ctrl_op_json`
    MS_CHECK(ms_ctrl_op_json(nullptr, "plan_turn_transition", "{}") == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    // 5. `ctrl.evaluate_session_slos`
    const nlohmann::json slo_ok_req = {
        {"policy", pol_j},
        {"ar_ttfts_ms", nlohmann::json::array({200.0})},
        {"ar_tpots_ms", nlohmann::json::array({55.0, 60.0, 58.0})},
        {"dit_turns_ms", nlohmann::json::array({6000.0})},
        {"dit_heights", nlohmann::json::array({512})},
        {"dit_steps", nlohmann::json::array({20})},
        {"slo_time_scale", 1.0},
    };
    const auto slo_ok = take_json(ms_control_rpc_json("ctrl.evaluate_session_slos", slo_ok_req.dump().c_str()));
    MS_CHECK(slo_ok.at("ar_slo_met").get<bool>() == true);
    MS_CHECK(slo_ok.at("dit_slo_met").get<bool>() == true);
    MS_CHECK(slo_ok.at("joint_slo_met").get<bool>() == true);

    const nlohmann::json slo_fail_req = {
        {"policy", pol_j},
        {"ar_ttfts_ms", nlohmann::json::array({200.0})},
        {"ar_tpots_ms", nlohmann::json::array({55.0, 60.0})},
        {"dit_turns_ms", nlohmann::json::array({999999.0})},
        {"dit_heights", nlohmann::json::array({512})},
        {"dit_steps", nlohmann::json::array({20})},
        {"slo_time_scale", 1.0},
    };
    const auto slo_fail = take_json(ms_control_rpc_json("ctrl.evaluate_session_slos", slo_fail_req.dump().c_str()));
    MS_CHECK(slo_fail.at("ar_slo_met").get<bool>() == true);
    MS_CHECK(slo_fail.at("dit_slo_met").get<bool>() == false);
    MS_CHECK(slo_fail.at("joint_slo_met").get<bool>() == false);

    // Modality-normalized AR TTFT through C API (`ar_turn_has_image` / `ar_turn_num_images` / `ar_turn_image_res`)
    const nlohmann::json slo_text_ttft_fail = {
        {"policy", pol_j},
        {"ar_ttfts_ms", nlohmann::json::array({320.0})},
        {"ar_tpots_ms", nlohmann::json::array({55.0})},
        {"ar_turn_has_image", nlohmann::json::array({false})},
        {"ar_turn_num_images", nlohmann::json::array({0})},
        {"ar_turn_image_res", nlohmann::json::array({512})},
    };
    const auto slo_mod_fail =
        take_json(ms_control_rpc_json("ctrl.evaluate_session_slos", slo_text_ttft_fail.dump().c_str()));
    MS_CHECK(slo_mod_fail.at("ar_slo_met").get<bool>() == false);

    // 6. `ctrl.aggregate_report`
    const nlohmann::json outcomes = nlohmann::json::array({
        {{"status", "ok"},
         {"phase_label", "steady"},
         {"arrival_offset_s", 1.0},
         {"e2e_ms", 6500.0},
         {"active_jct_ms", 6500.0},
         {"planned_turns", 1},
         {"ar_ttfts_ms", nlohmann::json::array({150.0})},
         {"ar_tpots_ms", nlohmann::json::array({50.0, 52.0})},
         {"dit_turns_ms", nlohmann::json::array({6000.0})},
         {"dit_turn_heights", nlohmann::json::array({512})},
         {"dit_turn_steps", nlohmann::json::array({20})}},
        {{"status", "oom"},
         {"phase_label", "steady"},
         {"arrival_offset_s", 2.0},
         {"planned_turns", 1}},
    });
    const nlohmann::json wstats = nlohmann::json::array({
        {{"combined_physical_mib", 24000.0}, {"oom_count", 0}},
        {{"combined_physical_mib", 39000.0}, {"oom_count", 1}},
    });
    const nlohmann::json agg_req = {
        {"policy", pol_j},
        {"suite_name", "unit_suite"},
        {"offered_qps", 1.0},
        {"wall_seconds", 10.0},
        {"host_shmem_delta_gib", 0.5},
        {"outcomes", outcomes},
        {"worker_stats", wstats},
    };
    const auto agg = take_json(ms_control_rpc_json("ctrl.aggregate_report", agg_req.dump().c_str()));
    MS_CHECK(agg.at("total_sessions").get<int>() == 2);
    MS_CHECK(agg.at("completed_sessions").get<int>() == 1);
    MS_CHECK(agg.at("oom_sessions").get<int>() == 1);
    MS_CHECK(agg.at("worker_oom_count").get<int>() == 1);
    MS_CHECK(std::fabs(agg.at("joint_slo_attainment_pct").get<double>() - 50.0) < 1e-6);

    // Object-form `worker_stats` (with top-level NVML utilization + nested `workers` array) must be preserved.
    const nlohmann::json agg_obj_req = {
        {"policy", pol_j},
        {"suite_name", "unit_suite_obj"},
        {"offered_qps", 1.0},
        {"wall_seconds", 10.0},
        {"host_shmem_delta_gib", 0.0},
        {"outcomes", outcomes},
        {"worker_stats",
         {{"nvml_sm_util_mean_pct", 81.25},
          {"workers", nlohmann::json::array({{{"combined_physical_mib", 24000.0}, {"oom_count", 2}}})}}},
    };
    const auto agg_obj = take_json(ms_control_rpc_json("ctrl.aggregate_report", agg_obj_req.dump().c_str()));
    MS_CHECK(agg_obj.at("worker_oom_count").get<int>() == 2);
    MS_CHECK(std::fabs(agg_obj.at("nvml_sm_util_mean_pct").get<double>() - 81.25) < 1e-6);

    // Boolean `active_dit_slo_critical` + `feasible_queue_wait_ms` forwarding on router JSON-RPC.
    const nlohmann::json init2_req = {
        {"num_gpus", 2},
        {"initial_alphas", {{"0", 1.0}, {"1", 1.0}}},
        {"kv_free_bytes", {{"0", 16LL * 1024 * kMiB}, {"1", 16LL * 1024 * kMiB}}},
    };
    take_json(ms_router_op_json(router, "init_workers", init2_req.dump().c_str()));
    const auto sel_bool = take_json(ms_router_op_json(
        router,
        "select_initial_gpu",
        R"({"num_gpus":2,"routing_mode":"dual_path","preemption_mode":"layer_chunk","modality_plan":"ar_only","gpu_busy":{"0":true,"1":true},"active_dit_ranks":{"0":1,"1":1},"active_preemptions":{"0":0,"1":0},"active_dit_slo_critical":{"0":true,"1":false}})"));
    MS_CHECK(sel_bool.at("gpu_id").get<int>() == 1);

    const nlohmann::json par_req = {
        {"routing_mode", "dual_path"},
        {"est_dit_ms", 4200.0},
        {"now_ms", 100.0},
        {"feasible_queue_wait_ms", {{"0", 5000.0}, {"1", 0.0}}},
        {"req",
         {{"req_id", "r_par"},
          {"src_gpu", 0},
          {"architecture", "tight_mot"},
          {"kv_bytes", 128LL * kMiB},
          {"gen_expert_bytes", 12446LL * kMiB},
          {"dit_step1_ms", 500.0},
          {"dit_total_steps", 20},
          {"resolution", 512}}},
    };
    const auto par_res = take_json(ms_router_op_json(router, "plan_and_reserve", par_req.dump().c_str()));
    MS_CHECK(par_res.at("decision").at("dst_gpu").get<int>() == 1);

    ms_ctrl_destroy(ctrl);
    ms_router_destroy(router);
    ms_pacer_destroy(pacer);
}

void test_c_api_gpu_queue_and_atlas() {
    // Null guards
    MS_CHECK(ms_gpu_queue_op_json(nullptr, "select", "{}") == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    MS_CHECK(ms_gpu_queue_op_json(nullptr, "stats", "{}") == nullptr);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    ms_gpu_queue_t* q = ms_gpu_queue_create(R"({"mode":"memory_slack","max_wait_aging_ms":5000.0,"max_bypasses":2})");
    MS_CHECK(q != nullptr);
    if (!q) return;

    const std::string req = R"({
        "now_ms": 200.0,
        "live_free_mem_bytes": 4294967296,
        "waiters": [
            {"waiter_id": 1, "enqueue_ms": 100.0, "est_mem_bytes": 8589934592, "est_exec_ms": 8000.0, "slo_deadline_ms": 50000.0, "op_priority": 1, "bypass_count": 0},
            {"waiter_id": 2, "enqueue_ms": 120.0, "est_mem_bytes": 1073741824, "est_exec_ms": 2000.0, "slo_deadline_ms": 6000.0, "op_priority": 1, "bypass_count": 0}
        ]
    })";
    const auto resp = take_json(ms_gpu_queue_op_json(q, "select", req.c_str()));
    MS_CHECK(resp.at("selected").at("waiter_id").get<uint64_t>() == 2);
    MS_CHECK(resp.at("selected").at("memory_bypass").get<bool>() == true);
    MS_CHECK(resp.at("remaining_waiters").size() == 1);
    MS_CHECK(resp.at("remaining_waiters")[0].at("bypass_count").get<int>() == 1);
    const auto st = take_json(ms_gpu_queue_op_json(q, "stats", "{}"));
    MS_CHECK(st.at("memory_bypasses_total").get<int64_t>() == 1);
    ms_gpu_queue_destroy(q);

    // 3D Performance Atlas C ABI estimate across all 3 modes.
    const auto est_atlas = take_json(ms_control_rpc_json(
        "atlas.estimate",
        R"({"cost_model_mode":"atlas_3d","model_family":"bagel","resolution":1024,"alpha_g":0.0,"is_post_evict":false,"colocated_ar_b":2})"));
    const auto est_legacy = take_json(ms_control_rpc_json(
        "atlas.estimate",
        R"({"cost_model_mode":"legacy_analytical","model_family":"bagel","resolution":1024,"alpha_g":0.0,"is_post_evict":false,"colocated_ar_b":2})"));
    MS_CHECK(est_atlas.at("from_atlas").get<bool>() == true);
    MS_CHECK(std::fabs(est_atlas.at("exposed_stall_ms").get<double>() - 194.30) < 0.1);
    MS_CHECK(est_atlas.at("dit_step_stretch_factor").get<double>() > 1.2);
    MS_CHECK(est_legacy.at("exposed_stall_ms").get<double>() > 1000.0);

    // Unified C ABI coverage for `ADOPT-3/4/5/9` & Innovation 5 (`expert_register_variable`, `set_active_dit`, `set_soft_roles`).
    {
        ms_edf_t* edf = ms_edf_create(28, 101.4, 12.0, 10.5, 51.0, 8);
        MS_CHECK(edf != nullptr);
        if (edf) {
            MS_CHECK(ms_edf_predicted_ar_step_ms(edf, 4) > ms_edf_predicted_ar_step_ms(edf, 1));
            MS_CHECK(ms_edf_adaptive_chunk_layers_for_width(edf, -1.0, 8) < ms_edf_adaptive_chunk_layers_for_width(edf, -1.0, 1));
            MS_CHECK(ms_edf_record_ar_batch_width(edf, 70.0, 4) > 51.0);
            MS_CHECK(ms_edf_should_yield_for_width(edf, 10.0, 10.05, 10.5, 4) == 1);
            ms_edf_destroy(edf);
        }

        const auto topo_s = take_json(ms_control_rpc_json("topology.a100_default", "{}")).dump();
        ms_router_t* r = ms_router_create(topo_s.c_str(), nullptr, "{}");
        MS_CHECK(r != nullptr);
        if (r) {
            take_json(ms_router_op_json(r, "init_workers", R"({"num_gpus":2})"));
            take_json(ms_router_op_json(r, "set_active_dit", R"({"gpu_id":0,"resolution":1024,"remaining_ms":3500.0})"));
            take_json(ms_router_op_json(r, "set_soft_roles", R"({"roles":{"0":"vlm","1":"dec"}})"));
            const auto w0 = take_json(ms_router_op_json(r, "get_worker", R"({"gpu_id":0})"));
            const auto w1 = take_json(ms_router_op_json(r, "get_worker", R"({"gpu_id":1})"));
            MS_CHECK(w0.at("active_dit_resolution").get<int>() == 1024);
            MS_CHECK(w0.at("soft_role").get<std::string>() == "vlm");
            MS_CHECK(w1.at("soft_role").get<std::string>() == "dec");
            ms_router_destroy(r);
        }

        MsVmmConfigC vcfg = make_sim_vmm_cfg(80, 16, 16);
        vcfg.materialize_sim_va = 1;
        ms_vmm_t* vh = ms_vmm_create(&vcfg);
        MS_CHECK(vh != nullptr);
        if (vh) {
            const size_t strides[2] = {16, 64};
            const int eid = ms_vmm_expert_register_variable(vh, 2, strides, nullptr, 0);
            MS_CHECK(eid >= 0);
            MS_CHECK(ms_vmm_expert_layer_stride_bytes_at(vh, eid, 0) == 16 * kMiB);
            MS_CHECK(ms_vmm_expert_layer_stride_bytes_at(vh, eid, 1) == 64 * kMiB);
            uint64_t hptr = 0;
            size_t hlen = 0;
            const uint64_t sid = ms_vmm_kv_session_create(vh);
            const int32_t rid = ms_vmm_kv_region_alloc(vh, 4 * kMiB, sid);
            MS_CHECK(ms_vmm_kv_region_ensure(vh, rid, 2 * kMiB, nullptr) != 0);
            MS_CHECK(ms_vmm_kv_region_host_swap_view(vh, rid, &hptr, &hlen) == 1);
            MS_CHECK(ms_vmm_kv_region_free(vh, rid, nullptr) == 0);
            ms_vmm_kv_session_destroy(vh, sid);
            MS_CHECK(ms_vmm_shutdown(vh) == 0);
            ms_vmm_destroy(vh);
        }
    }
}

void test_wp1_bagel_budget_and_dit_reassign_c_api() {
    // 1. BAGEL budget JSON RPCs (`budget.bagel_cuda_reserve`, `budget.bagel_quota_overrides`, `budget.verify_bagel_quota`).
    const auto res_1 = take_json(
        ms_control_rpc_json("budget.bagel_cuda_reserve", R"({"num_gpus":1,"use_tripool_vmm":true})"));
    MS_CHECK(std::fabs(res_1.at("cuda_reserve_mib").get<double>() - 1216.0) < 1e-6);
    const auto res_16 = take_json(
        ms_control_rpc_json("budget.bagel_cuda_reserve", R"({"num_gpus":16,"use_tripool_vmm":true})"));
    MS_CHECK(std::fabs(res_16.at("cuda_reserve_mib").get<double>() - 1664.0) < 1e-6);
    const auto iv_res_8 = take_json(
        ms_control_rpc_json("budget.internvlu_cuda_reserve", R"({"num_gpus":8,"use_tripool_vmm":false})"));
    MS_CHECK(std::fabs(iv_res_8.at("cuda_reserve_mib").get<double>() - 1344.0) < 1e-6);
    const auto iv_res_16 = take_json(
        ms_control_rpc_json("budget.internvlu_cuda_reserve", R"({"num_gpus":16,"use_tripool_vmm":true})"));
    MS_CHECK(std::fabs(iv_res_16.at("cuda_reserve_mib").get<double>() - 1664.0) < 1e-6);

    const auto bag_ov = take_json(ms_control_rpc_json(
        "budget.bagel_quota_overrides", R"({"policy_name":"morphserve","num_gpus":8,"constrained_gib":35.0})"));
    MS_CHECK(bag_ov.at("overrides").at("super_pool_mib").get<int>() == 12544);
    MS_CHECK(bag_ov.at("overrides").at("fine_kv_pool_mib").get<int>() == 1920);
    MS_CHECK(std::fabs(bag_ov.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 19968.0) < 1e-6);

    const nlohmann::json pol_req = {
        {"policy_name", "morphserve"},
        {"num_gpus", 8},
        {"overrides", bag_ov.at("overrides")},
    };
    const auto pol_bag = take_json(ms_control_rpc_json("policy.from_preset", pol_req.dump().c_str()));
    const nlohmann::json ver_req = {
        {"policy", pol_bag},
        {"constrained_gib", 35.0},
        {"run_result",
         {{"peak_pytorch_reserved_mib", 18000.0},
          {"vmm_physical_pool_mib", 14464.0},
          {"peak_nvml_used_mib", 34500.0},
          {"vmm_overflow_creates", 0}}},
    };
    const auto ver_ok = take_json(ms_control_rpc_json("budget.verify_bagel_quota", ver_req.dump().c_str()));
    MS_CHECK(ver_ok.at("within_quota").get<bool>() == true);

    // 1b. InternVL-U 12 GiB quota overrides subtract symmetric CUDA/NCCL driver reserve for MorphServe & baselines.
    const auto ivl_ms8 = take_json(ms_control_rpc_json(
        "budget.internvlu_quota_overrides",
        R"({"policy_name":"morphserve","num_gpus":8,"vendor_dir":"/tmp","constrained_gib":12.0,"total_gpu_gib":40.0})"));
    MS_CHECK(std::fabs(ivl_ms8.at("budget").at("cuda_nccl_reserve_mib").get<double>() - 1408.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_ms8.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 4192.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_ms8.at("budget").at("runtime_combined_budget_mib").get<double>() - 10880.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_ms8.at("overrides").at("gpu_memory_fraction").get<double>() - 0.265625) < 1e-6);

    const auto ivl_base8 = take_json(ms_control_rpc_json(
        "budget.internvlu_quota_overrides",
        R"({"policy_name":"prism_tetriserve_coloc","num_gpus":8,"vendor_dir":"/tmp","constrained_gib":12.0,"total_gpu_gib":40.0})"));
    MS_CHECK(std::fabs(ivl_base8.at("budget").at("cuda_nccl_reserve_mib").get<double>() - 1344.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_base8.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 10944.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_base8.at("overrides").at("gpu_memory_fraction").get<double>() - 0.267188) < 1e-6);

    const auto ivl_base1 = take_json(ms_control_rpc_json(
        "budget.internvlu_quota_overrides",
        R"({"policy_name":"monolithic_dp","num_gpus":1,"vendor_dir":"/tmp","constrained_gib":12.0,"total_gpu_gib":40.0})"));
    MS_CHECK(std::fabs(ivl_base1.at("budget").at("cuda_nccl_reserve_mib").get<double>() - 1152.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_base1.at("budget").at("runtime_pytorch_budget_mib").get<double>() - 11136.0) < 1e-6);
    MS_CHECK(std::fabs(ivl_base1.at("overrides").at("gpu_memory_fraction").get<double>() - 0.271875) < 1e-6);

    // 2. Router `reserve_dit_queue` & `reassign_dit_reservation` JSON RPCs.
    const auto topo_s = take_json(ms_control_rpc_json("topology.a100_default", "{}")).dump();
    ms_router_t* r = ms_router_create(topo_s.c_str(), nullptr, "{}");
    MS_CHECK(r != nullptr);
    if (!r) return;

    const int64_t kv16g = 16LL * 1024 * static_cast<int64_t>(kMiB);
    const int64_t kv400m = 400LL * static_cast<int64_t>(kMiB);
    const nlohmann::json init_req = {
        {"num_gpus", 3},
        {"kv_free_bytes", {{"0", kv16g}, {"1", kv16g}, {"2", kv16g}}},
    };
    take_json(ms_router_op_json(r, "init_workers", init_req.dump().c_str()));
    take_json(ms_router_op_json(r, "reserve_dit_queue", R"({"gpu_id":1,"est_dit_ms":4500.0})"));
    const nlohmann::json rkv_req = {{"gpu_id", 1}, {"reserved_kv_bytes", kv400m}};
    take_json(ms_router_op_json(r, "reserve_kv_bytes", rkv_req.dump().c_str()));

    const nlohmann::json move_req = {
        {"old_gpu", 1},
        {"new_gpu", 2},
        {"est_dit_ms", 4500.0},
        {"kv_bytes_to_move", kv400m},
        {"release_kv_on_new", false},
    };
    take_json(ms_router_op_json(r, "reassign_dit_reservation", move_req.dump().c_str()));
    const auto w1_mid = take_json(ms_router_op_json(r, "get_worker", R"({"gpu_id":1})"));
    const auto w2_mid = take_json(ms_router_op_json(r, "get_worker", R"({"gpu_id":2})"));
    MS_CHECK(std::fabs(w1_mid.at("queue_wait_ms").get<double>() - 0.0) < 1e-6);
    MS_CHECK(std::fabs(w2_mid.at("queue_wait_ms").get<double>() - 4500.0) < 1e-6);
    MS_CHECK(w1_mid.at("kv_free_bytes").get<int64_t>() == kv16g);
    MS_CHECK(w2_mid.at("kv_free_bytes").get<int64_t>() == kv16g - kv400m);

    const nlohmann::json rel_req = {
        {"old_gpu", 2},
        {"new_gpu", 0},
        {"est_dit_ms", 4500.0},
        {"kv_bytes_to_move", kv400m},
        {"release_kv_on_new", true},
    };
    take_json(ms_router_op_json(r, "reassign_dit_reservation", rel_req.dump().c_str()));
    const auto w2_end = take_json(ms_router_op_json(r, "get_worker", R"({"gpu_id":2})"));
    const auto w0_end = take_json(ms_router_op_json(r, "get_worker", R"({"gpu_id":0})"));
    MS_CHECK(std::fabs(w2_end.at("queue_wait_ms").get<double>() - 0.0) < 1e-6);
    MS_CHECK(std::fabs(w0_end.at("queue_wait_ms").get<double>() - 4500.0) < 1e-6);
    MS_CHECK(w2_end.at("kv_free_bytes").get<int64_t>() == kv16g);
    MS_CHECK(w0_end.at("kv_free_bytes").get<int64_t>() == kv16g);

    ms_router_destroy(r);
}

void test_additive_vmm_apis_tls_errors_and_rpc_forwarding() {
    // 1. Null-handle guards & clean error reporting on additive & hardened C ABI symbols.
    uint64_t pt = 1, pf = 1, kf = 1;
    MS_CHECK(ms_vmm_quick_pool_bytes(nullptr, &pt, &pf, &kf) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    MS_CHECK(pt == 0 && pf == 0 && kf == 0);

    MS_CHECK(ms_vmm_kv_session_any_swapped(nullptr, 1) == 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_vmm_kv_free_bytes(nullptr, 0, 0) == 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_vmm_sync_kv_free_bytes(nullptr, 0, 0) == 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_pacer_predicted_wait_ms(nullptr, 0, 0.0) < 0.0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    MS_CHECK(ms_cuda_memcpy_htod(0, 0x1000, nullptr, 16) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
    MS_CHECK(ms_cuda_memcpy_dtoh(0, nullptr, 0x1000, 16) < 0);
    MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

    ms_edf_t* edf = ms_edf_create(28, 100.0, 10.0, 10.0, 50.0, 4);
    MS_CHECK(edf != nullptr);
    if (edf) {
        MS_CHECK(ms_edf_select_microbatch(edf, 1.0, nullptr, 2, 0, nullptr, nullptr, nullptr, nullptr) < 0);
        MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
        ms_edf_destroy(edf);
    }

    // 2. Additive fast VMM APIs (`ms_vmm_quick_pool_bytes`, `ms_vmm_kv_session_any_swapped`) & TLS error propagation.
    MsVmmConfigC cfg = make_sim_vmm_cfg(32, 8, 8);
    cfg.materialize_sim_va = 1;
    ms_vmm_t* h = ms_vmm_create(&cfg);
    MS_CHECK(h != nullptr);
    if (h) {
        MS_CHECK(ms_vmm_quick_pool_bytes(h, &pt, &pf, &kf) == 0);
        MS_CHECK(ms_last_error_code() == MS_OK);
        MS_CHECK(pt == 40 * kMiB && pf == 40 * kMiB && kf == 40 * kMiB);

        // Non-OOM TriPoolVMM error-sentinel returns now propagate structured TLS errors!
        MS_CHECK(ms_vmm_kv_region_ensure(h, 9999, 2 * kMiB, nullptr) == 0);
        MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);
        MS_CHECK(std::strlen(ms_last_error()) > 0);

        MS_CHECK(ms_vmm_kv_free_page(h, -5, nullptr) < 0);
        MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

        MS_CHECK(ms_vmm_expert_register(h, 0, 8, nullptr, 0) < 0);
        MS_CHECK(ms_last_error_code() == MS_ERR_INVALID_ARG);

        const uint64_t sid = ms_vmm_kv_session_create(h);
        const int32_t rid = ms_vmm_kv_region_alloc(h, 4 * kMiB, sid);
        MS_CHECK(rid >= 0);
        MS_CHECK(ms_vmm_kv_region_ensure(h, rid, 2 * kMiB, nullptr) != 0);
        MS_CHECK(ms_last_error_code() == MS_OK);

        // Resident host_swap_view returns 1 (not an error -> MS_OK).
        uint64_t hptr = 0;
        size_t hlen = 0;
        MS_CHECK(ms_vmm_kv_region_host_swap_view(h, rid, &hptr, &hlen) == 1);
        MS_CHECK(ms_last_error_code() == MS_OK);

        MS_CHECK(ms_vmm_kv_session_any_swapped(h, sid) == 0);
        MS_CHECK(ms_vmm_kv_region_swap_out_async(h, rid, 2 * kMiB, nullptr) == 1);
        MS_CHECK(ms_vmm_kv_session_any_swapped(h, sid) == 1);
        MS_CHECK(ms_vmm_kv_flush_swaps(h) == 0);
        MS_CHECK(ms_vmm_kv_session_any_swapped(h, sid) == 1);
        MS_CHECK(ms_vmm_kv_session_mark_active(h, sid, nullptr) == 0);
        MS_CHECK(ms_vmm_kv_session_any_swapped(h, sid) == 0);

        MS_CHECK(ms_vmm_kv_region_free(h, rid, nullptr) == 0);
        ms_vmm_kv_session_destroy(h, sid);
        MS_CHECK(ms_vmm_shutdown(h) == 0);
        ms_vmm_destroy(h);
    }

    // 3. `ctrl.evaluate_session_slos` forwarding `ar_tpot_time_scale` & `ctrl.aggregate_report` forwarding
    //    `slo_time_scale`, `sim_extra_fields`, `include_sessions`, `ar_tpot_time_scale` + `"rejected"` status.
    const auto pol_j = take_json(ms_control_rpc_json("policy.from_preset", R"({"policy_name":"morphserve","num_gpus":8})"));
    const nlohmann::json slo_tpot_loose = {
        {"policy", pol_j},
        {"ar_ttfts_ms", nlohmann::json::array({150.0})},
        {"ar_tpots_ms", nlohmann::json::array({120.0, 120.0})},
        {"ar_tpot_time_scale", 2.0},
    };
    const nlohmann::json slo_tpot_tight = {
        {"policy", pol_j},
        {"ar_ttfts_ms", nlohmann::json::array({150.0})},
        {"ar_tpots_ms", nlohmann::json::array({120.0, 120.0})},
        {"ar_tpot_time_scale", 0.5},
    };
    MS_CHECK(take_json(ms_control_rpc_json("ctrl.evaluate_session_slos", slo_tpot_loose.dump().c_str()))
                 .at("ar_slo_met")
                 .get<bool>() == true);
    MS_CHECK(take_json(ms_control_rpc_json("ctrl.evaluate_session_slos", slo_tpot_tight.dump().c_str()))
                 .at("ar_slo_met")
                 .get<bool>() == false);

    const nlohmann::json outcomes_rej = nlohmann::json::array({
        {{"status", "ok"},
         {"phase_label", "steady"},
         {"arrival_offset_s", 1.0},
         {"e2e_ms", 6500.0},
         {"active_jct_ms", 6500.0},
         {"planned_turns", 1},
         {"ar_ttfts_ms", nlohmann::json::array({150.0})},
         {"ar_tpots_ms", nlohmann::json::array({120.0})},
         {"dit_turns_ms", nlohmann::json::array({6000.0})},
         {"dit_turn_heights", nlohmann::json::array({512})},
         {"dit_turn_steps", nlohmann::json::array({20})}},
        {{"status", "rejected"},
         {"phase_label", "steady"},
         {"arrival_offset_s", 2.0},
         {"planned_turns", 1}},
    });
    const nlohmann::json agg_fwd = {
        {"policy", pol_j},
        {"suite_name", "unit_fwd_rej"},
        {"offered_qps", 1.0},
        {"wall_seconds", 10.0},
        {"host_shmem_delta_gib", 0.0},
        {"outcomes", outcomes_rej},
        {"worker_stats", nlohmann::json::array()},
        {"slo_time_scale", 2.0},
        {"ar_tpot_time_scale", 2.0},
        {"include_sessions", false},
        {"sim_extra_fields", {{"custom_tag", "ws1_check"}}},
    };
    const auto rep_fwd = take_json(ms_control_rpc_json("ctrl.aggregate_report", agg_fwd.dump().c_str()));
    MS_CHECK(rep_fwd.at("custom_tag").get<std::string>() == "ws1_check");
    MS_CHECK(!rep_fwd.contains("sessions"));
    MS_CHECK(rep_fwd.at("rejected_sessions").get<int>() == 1);
    MS_CHECK(rep_fwd.at("steady_rejected_sessions").get<int>() == 1);
    MS_CHECK(rep_fwd.at("error_sessions").get<int>() == 0);
    MS_CHECK(rep_fwd.at("oom_sessions").get<int>() == 0);
    MS_CHECK(rep_fwd.at("status").get<std::string>() == "ok");
}

}  // namespace

int main() {
    test_vmm_null_guards_and_tripool_pluggable_safety();
    test_vmm_coalesce_oom_pinning_multi_exclude_and_headroom();
    test_policy_and_sim_override_forwarding();
    test_router_and_control_engine_c_api();
    test_c_api_gpu_queue_and_atlas();
    test_wp1_bagel_budget_and_dit_reassign_c_api();
    test_additive_vmm_apis_tls_errors_and_rpc_forwarding();

    if (g_failures != 0) {
        std::cerr << "[FAIL] test_c_api (" << g_failures << " failures)\n";
        return 1;
    }
    std::cout << "[PASS] test_c_api\n";
    return 0;
}
