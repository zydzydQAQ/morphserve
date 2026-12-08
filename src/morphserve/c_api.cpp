#include "morphserve/c_api.h"

#include "morphserve/control/budget_planner.hpp"
#include "morphserve/control/gpu_queue_scheduler.hpp"
#include "morphserve/control/morph_controller.hpp"
#include "morphserve/control/performance_atlas.hpp"
#include "morphserve/control/policy.hpp"
#include "morphserve/control/preempt_edf.hpp"
#include "morphserve/control/report_aggregator.hpp"
#include "morphserve/control/router.hpp"
#include "morphserve/control/topology.hpp"
#include "morphserve/runtime/cuda_driver.hpp"
#include "morphserve/runtime/h2d_pacer.hpp"
#include "morphserve/runtime/numa_mirror.hpp"
#include "morphserve/runtime/peer_transport.hpp"
#include "morphserve/vmm/tripool_vmm.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

struct ms_vmm_handle {
    std::shared_ptr<morphserve::vmm::TriPoolVMM> ptr;
};
struct ms_mirror_handle {
    std::unique_ptr<morphserve::runtime::NumaMemfdMirror> ptr;
};
struct ms_pacer_handle {
    std::shared_ptr<morphserve::runtime::HalfNodeH2DPacer> ptr;
};
struct ms_transport_handle {
    std::unique_ptr<morphserve::runtime::PeerByteTransport> ptr;
};
struct ms_mem_bus_handle {
    std::shared_ptr<morphserve::runtime::InMemoryTransportBus> ptr;
};
struct ms_edf_handle {
    morphserve::control::PreemptEdfController ctrl;
};
struct ms_router_handle {
    std::shared_ptr<morphserve::control::DualPathMorphRouter> ptr;
};
struct ms_ctrl_handle {
    std::shared_ptr<morphserve::control::MorphControlEngine> ptr;
};
struct ms_gpu_queue_handle {
    std::unique_ptr<morphserve::control::GpuWaitQueueScheduler> ptr;
};

static_assert(
    sizeof(UnifiedVmmStatsC) == sizeof(morphserve::vmm::UnifiedVmmStatsPod),
    "UnifiedVmmStatsC and UnifiedVmmStatsPod must have identical byte size");
static_assert(
    offsetof(UnifiedVmmStatsC, expert_wait_us) == offsetof(morphserve::vmm::UnifiedVmmStatsPod, expert_wait_us),
    "UnifiedVmmStatsC and UnifiedVmmStatsPod expert_wait_us offset must match");

namespace {

namespace ctrl = morphserve::control;
namespace rt = morphserve::runtime;
namespace vmm = morphserve::vmm;
using json = nlohmann::json;

thread_local std::string g_tls_error;
thread_local int g_tls_error_code = MS_OK;

void clear_err() noexcept {
    g_tls_error.clear();
    g_tls_error_code = MS_OK;
}

void set_err_code_msg(int code, const char* msg) noexcept {
    g_tls_error_code = code;
    try {
        g_tls_error = msg ? msg : "unknown error";
    } catch (...) {
    }
}

void capture_current_exception() noexcept {
    try {
        throw;
    } catch (const vmm::VmmOutOfMemoryError& e) {
        set_err_code_msg(MS_ERR_OOM, e.what());
    } catch (const std::invalid_argument& e) {
        set_err_code_msg(MS_ERR_INVALID_ARG, e.what());
    } catch (const std::out_of_range& e) {
        set_err_code_msg(MS_ERR_INVALID_ARG, e.what());
    } catch (const json::exception& e) {
        set_err_code_msg(MS_ERR_INVALID_ARG, e.what());
    } catch (const std::bad_alloc& e) {
        set_err_code_msg(MS_ERR_OOM, e.what());
    } catch (const std::exception& e) {
        set_err_code_msg(MS_ERR_RUNTIME, e.what());
    } catch (...) {
        set_err_code_msg(MS_ERR_RUNTIME, "unknown C++ exception");
    }
}

template <typename Ret, typename Fn>
Ret capi_try(Ret err_val, Fn&& fn) noexcept {
    clear_err();
    try {
        return fn();
    } catch (...) {
        capture_current_exception();
        return err_val;
    }
}

template <typename Handle, typename Ret, typename Fn>
Ret capi_handle(Handle* h, const char* err_msg, Ret err_val, Fn&& fn) noexcept {
    clear_err();
    if (!h || !h->ptr) {
        set_err_code_msg(MS_ERR_INVALID_ARG, err_msg);
        return err_val;
    }
    try {
        return fn(*h->ptr);
    } catch (...) {
        capture_current_exception();
        return err_val;
    }
}

template <typename Handle, typename Fn>
void capi_handle_void(Handle* h, Fn&& fn) noexcept {
    clear_err();
    if (!h || !h->ptr) return;
    try {
        fn(*h->ptr);
    } catch (...) {
        capture_current_exception();
    }
}

void sync_vmm_tls_err() noexcept {
    const int code = vmm::vmm_tls_error_code();
    if (code != MS_OK) {
        set_err_code_msg(code, vmm::vmm_tls_error_msg().c_str());
        vmm::clear_vmm_tls_error();
    }
}

template <typename Ret, typename Fn>
Ret capi_vmm(ms_vmm_t* h, const char* err_msg, Ret err_val, Fn&& fn) noexcept {
    clear_err();
    vmm::clear_vmm_tls_error();
    if (!h || !h->ptr) {
        set_err_code_msg(MS_ERR_INVALID_ARG, err_msg);
        return err_val;
    }
    try {
        Ret res = fn(*h->ptr);
        sync_vmm_tls_err();
        return res;
    } catch (...) {
        vmm::clear_vmm_tls_error();
        capture_current_exception();
        return err_val;
    }
}

char* dup_json_str(const json& j) {
    const std::string s = j.dump();
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (!out) throw std::bad_alloc();
    std::memcpy(out, s.data(), s.size() + 1);
    return out;
}

json parse_json_obj(const char* raw) {
    return (raw && raw[0]) ? json::parse(raw) : json::object();
}

const json& obj_or_empty(const json& j, const char* key) {
    static const json kEmptyObj = json::object();
    return (j.is_object() && j.contains(key) && j[key].is_object()) ? j[key] : kEmptyObj;
}

const json& arr_or_empty(const json& j, const char* key) {
    static const json kEmptyArr = json::array();
    return (j.is_object() && j.contains(key) && j[key].is_array()) ? j[key] : kEmptyArr;
}

template <typename T>
std::optional<T> opt_field(const json& j, const char* key) {
    if (j.is_object() && j.contains(key) && !j[key].is_null()) {
        if constexpr (std::is_same_v<T, bool>) {
            if (!j[key].is_boolean()) return std::nullopt;
        } else if constexpr (std::is_arithmetic_v<T>) {
            if (!j[key].is_number()) return std::nullopt;
        }
        return j[key].get<T>();
    }
    return std::nullopt;
}

template <typename T>
std::map<int, T> parse_int_map_t(const json& j, const char* key) {
    std::map<int, T> out;
    if (j.is_object() && j.contains(key) && j[key].is_object()) {
        for (auto it = j[key].begin(); it != j[key].end(); ++it) {
            if constexpr (std::is_floating_point_v<T>) {
                if (!it.value().is_number()) continue;
            } else if constexpr (std::is_same_v<T, int>) {
                if (it.value().is_boolean()) {
                    out[std::stoi(it.key())] = it.value().get<bool>() ? 1 : 0;
                    continue;
                }
            }
            out[std::stoi(it.key())] = it.value().get<T>();
        }
    }
    return out;
}

std::map<int, ctrl::WorkerState> parse_ext_workers(const json& j) {
    std::map<int, ctrl::WorkerState> out;
    if (j.is_object()) {
        for (auto it = j.begin(); it != j.end(); ++it) {
            const int gid = std::stoi(it.key());
            auto ws = ctrl::WorkerState::from_json(it.value());
            ws.gpu_id = gid;
            out[gid] = std::move(ws);
        }
    }
    return out;
}

json workers_to_json(const std::map<int, ctrl::WorkerState>& ws_map) {
    json out = json::object();
    for (const auto& [gid, ws] : ws_map) out[std::to_string(gid)] = ws.to_json();
    return out;
}

std::vector<double> parse_double_vec(const json& j, const char* key) {
    std::vector<double> out;
    if (j.is_object() && j.contains(key) && j[key].is_array()) {
        out.reserve(j[key].size());
        for (const auto& v : j[key]) {
            if (v.is_number()) out.push_back(v.get<double>());
        }
    }
    return out;
}

std::vector<int> parse_int_vec(const json& j, const char* key) {
    std::vector<int> out;
    if (j.is_object() && j.contains(key) && j[key].is_array()) {
        out.reserve(j[key].size());
        for (const auto& v : j[key]) {
            if (v.is_boolean()) out.push_back(v.get<bool>() ? 1 : 0);
            else if (v.is_number()) out.push_back(v.get<int>());
        }
    }
    return out;
}

std::vector<std::vector<double>> parse_nested_double_vec(const json& j, const char* key) {
    std::vector<std::vector<double>> out;
    if (j.is_object() && j.contains(key) && j[key].is_array()) {
        out.reserve(j[key].size());
        for (const auto& row : j[key]) {
            if (!row.is_array()) continue;
            std::vector<double> tv;
            tv.reserve(row.size());
            for (const auto& v : row) {
                if (v.is_number()) tv.push_back(v.get<double>());
            }
            out.push_back(std::move(tv));
        }
    }
    return out;
}

json serialize_named_policy_list(const std::vector<std::pair<std::string, ctrl::PolicyConfig>>& items) {
    json arr = json::array();
    for (const auto& [label, cfg] : items) arr.push_back({{"label", label}, {"config", cfg.to_json()}});
    return arr;
}

template <typename CopyFn>
int cuda_memcpy_ctx(int device, const char* tag, CopyFn&& copy_fn) {
    return capi_try(-1, [&]() -> int {
        auto& drv = rt::CudaDriver::instance();
        if (drv.cuInit(0) != CUDA_SUCCESS) {
            set_err_code_msg(MS_ERR_RUNTIME, (std::string(tag) + ": cuInit failed").c_str());
            return -1;
        }
        CUdevice dev = 0;
        CUcontext ctx = nullptr;
        if (drv.cuDeviceGet(&dev, device) != CUDA_SUCCESS) {
            set_err_code_msg(MS_ERR_RUNTIME, (std::string(tag) + ": cuDeviceGet failed").c_str());
            return -1;
        }
        if (drv.cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) {
            set_err_code_msg(MS_ERR_RUNTIME, (std::string(tag) + ": cuDevicePrimaryCtxRetain failed").c_str());
            return -1;
        }
        CUcontext prev = nullptr;
        const bool got_prev = (drv.cuCtxGetCurrent(&prev) == CUDA_SUCCESS);
        bool switched = false;
        struct CtxGuard {
            rt::CudaDriver& drv;
            CUdevice dev;
            CUcontext prev;
            bool got_prev;
            bool& switched;
            ~CtxGuard() noexcept {
                if (switched && got_prev) {
                    drv.cuCtxSetCurrent(prev);
                }
                drv.cuDevicePrimaryCtxRelease(dev);
            }
        } guard{drv, dev, prev, got_prev, switched};

        if (!got_prev || prev != ctx) {
            if (drv.cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
                set_err_code_msg(MS_ERR_RUNTIME, (std::string(tag) + ": cuCtxSetCurrent failed").c_str());
                return -1;
            }
            switched = true;
        }
        const CUresult rc = copy_fn(drv);
        if (rc != CUDA_SUCCESS) {
            set_err_code_msg(MS_ERR_RUNTIME, (std::string(tag) + ": memcpy failed").c_str());
            return -1;
        }
        return 0;
    });
}

json dispatch_control_rpc(const std::string& op, const json& j) {
    if (op == "policy.from_preset") {
        return ctrl::PolicyConfig::from_preset(
                   j.value("policy_name", std::string("")), j.value("num_gpus", 8), obj_or_empty(j, "overrides"))
            .to_json();
    }
    if (op == "policy.ablations") {
        return serialize_named_policy_list(ctrl::build_ablation_configs(j.value("num_gpus", 8), obj_or_empty(j, "overrides")));
    }
    if (op == "policy.static_splits") {
        return serialize_named_policy_list(ctrl::build_static_split_configs(j.value("num_gpus", 8), obj_or_empty(j, "overrides")));
    }
    if (op == "topology.default_op_profile") {
        return ctrl::default_operator_profile().to_json();
    }
    if (op == "topology.a100_default") {
        return ctrl::ClusterTopologyProfile::a100_pcie_8gpu_default().to_json();
    }
    if (op == "topology.multinode") {
        return ctrl::ClusterTopologyProfile::from_multinode_measurements(
                   j.value("world_size", 8),
                   j.value("gpus_per_node", 8),
                   j.value("intra_bw", 19.67),
                   j.value("socket_bw", 9.98),
                   j.value("inter_bw", 11.5),
                   j.value("solo_h2d_bw", 8.75),
                   j.value("agg_h2d_bw", 10.35),
                   j.value("gpu_name", std::string("NVIDIA A100-PCIE-40GB")),
                   j.value("intra_handoff_ms", 3.0),
                   j.value("inter_handoff_ms", 8.0))
            .to_json();
    }
    if (op == "topology.from_job0c") {
        return ctrl::ClusterTopologyProfile::from_job0c_report(j.value("path", std::string(""))).to_json();
    }
    if (op == "budget.internvlu_plan") {
        return ctrl::WorkerBudgetPlanner::compute_internvlu_memory_plan(
            j.value("total_dev_mib", 40960.0),
            j.value("free_dev_mib", 0.0),
            j.value("base_pytorch_alloc_mib", 4200.0),
            j.value("mirror_bytes", int64_t{0}),
            j.value("policy_super_pool_mib", 4864),
            j.value("policy_fine_kv_pool_mib", 512),
            j.value("super_handle_mib", 64),
            j.value("allow_vmm_overflow", true),
            opt_field<double>(j, "gpu_memory_fraction"),
            opt_field<double>(j, "gpu_memory_quota_mib"));
    }
    if (op == "budget.internvlu_quota_overrides") {
        const auto [ov, budget] = ctrl::WorkerBudgetPlanner::compute_internvlu_quota_overrides(
            j.value("policy_name", std::string("morphserve")),
            j.value("num_gpus", 8),
            j.value("vendor_dir", std::string("")),
            j.value("constrained_gib", 12.0),
            j.value("total_gpu_gib", 40.0));
        return {{"overrides", ov}, {"budget", budget}};
    }
    if (op == "budget.verify_internvlu_quota") {
        const auto pol = ctrl::PolicyConfig::from_json(obj_or_empty(j, "policy"));
        return ctrl::WorkerBudgetPlanner::verify_internvlu_memory_quota(
            obj_or_empty(j, "run_result"), pol, j.value("constrained_gib", 12.0));
    }
    if (op == "budget.bagel_cuda_reserve") {
        const double res_mib = ctrl::WorkerBudgetPlanner::bagel_quota_cuda_reserve_mib(
            j.value("num_gpus", 1),
            j.value("use_tripool_vmm", false));
        return {{"cuda_reserve_mib", res_mib}};
    }
    if (op == "budget.internvlu_cuda_reserve") {
        const double res_mib = ctrl::WorkerBudgetPlanner::internvlu_quota_cuda_reserve_mib(
            j.value("num_gpus", 1),
            j.value("use_tripool_vmm", false));
        return {{"cuda_reserve_mib", res_mib}};
    }
    if (op == "budget.bagel_quota_overrides") {
        return ctrl::WorkerBudgetPlanner::compute_bagel_quota_overrides(
            j.value("policy_name", std::string("morphserve")),
            j.value("num_gpus", 8),
            j.value("constrained_gib", 32.0));
    }
    if (op == "budget.verify_bagel_quota") {
        const auto pol = ctrl::PolicyConfig::from_json(obj_or_empty(j, "policy"));
        return ctrl::WorkerBudgetPlanner::verify_bagel_memory_quota(
            obj_or_empty(j, "run_result"), pol, j.value("constrained_gib", 32.0));
    }
    if (op == "ctrl.evaluate_session_slos") {
        const auto pol = ctrl::PolicyConfig::from_json(obj_or_empty(j, "policy"));
        const json& body = (j.contains("req") && j["req"].is_object()) ? j["req"] : j;
        const auto heights = body.contains("dit_heights")
                                 ? parse_int_vec(body, "dit_heights")
                                 : parse_int_vec(body, "dit_turn_heights");
        const auto steps = body.contains("dit_steps")
                               ? parse_int_vec(body, "dit_steps")
                               : parse_int_vec(body, "dit_turn_steps");
        const double slo_time_scale = opt_field<double>(body, "slo_time_scale")
                                          .value_or(opt_field<double>(j, "slo_time_scale").value_or(1.0));
        const double ar_tpot_time_scale = opt_field<double>(body, "ar_tpot_time_scale")
                                              .value_or(opt_field<double>(j, "ar_tpot_time_scale").value_or(-1.0));
        return ctrl::ReportAggregator::evaluate_session_slos(
            pol,
            parse_double_vec(body, "ar_ttfts_ms"),
            parse_double_vec(body, "ar_tpots_ms"),
            parse_double_vec(body, "dit_turns_ms"),
            heights,
            steps,
            parse_nested_double_vec(body, "ar_turn_tpots_ms"),
            slo_time_scale,
            parse_int_vec(body, "ar_turn_has_image"),
            parse_int_vec(body, "ar_turn_num_images"),
            parse_int_vec(body, "ar_turn_image_res"),
            ar_tpot_time_scale);
    }
    if (op == "ctrl.deterministic_think_dist_s") {
        const double v = ctrl::MorphControlEngine::deterministic_think_dist_s(
            j.value("session_id", std::string("")),
            j.value("turn_idx", 0),
            j.value("lo_s", 0.0),
            j.value("hi_s", 0.0),
            j.value("dist", std::string("lognormal")),
            j.value("median_s", 6.0),
            j.value("sigma", 0.75));
        return {{"think_s", v}};
    }
    if (op == "ctrl.aggregate_report") {
        const auto pol = ctrl::PolicyConfig::from_json(obj_or_empty(j, "policy"));
        static const json kEmptyWorkers = json::array();
        const json& wstats =
            (j.is_object() && j.contains("worker_stats") && (j["worker_stats"].is_array() || j["worker_stats"].is_object()))
                ? j["worker_stats"]
                : kEmptyWorkers;
        const double slo_time_scale = opt_field<double>(j, "slo_time_scale").value_or(1.0);
        const json& sim_extra_fields = obj_or_empty(j, "sim_extra_fields");
        const bool include_sessions = opt_field<bool>(j, "include_sessions").value_or(true);
        const double ar_tpot_time_scale = opt_field<double>(j, "ar_tpot_time_scale").value_or(-1.0);
        return ctrl::ReportAggregator::aggregate_cluster_run_report(
            pol,
            j.value("suite_name", std::string("")),
            j.value("offered_qps", 0.0),
            j.value("wall_seconds", 0.0),
            j.value("host_shmem_delta_gib", 0.0),
            arr_or_empty(j, "outcomes"),
            wstats,
            slo_time_scale,
            sim_extra_fields,
            include_sessions,
            ar_tpot_time_scale);
    }
    if (op == "atlas.estimate") {
        const auto atlas = (j.contains("atlas") && j["atlas"].is_object())
                               ? ctrl::PerformanceAtlas::from_json(j["atlas"])
                               : ctrl::PerformanceAtlas::a100_default();
        const std::string mode = j.value("cost_model_mode", std::string("pipeline_analytical"));
        const std::string fam = j.value("model_family", std::string("bagel"));
        const int res = j.value("resolution", 512);
        const double alpha = j.value("alpha_g", 0.5);
        const bool post_evict = j.value("is_post_evict", false);
        const int64_t exp_b = j.value("gen_expert_bytes", int64_t{12446LL * ctrl::kMiB});
        const double bw = j.value("bw_h2d_gbps", 11.04);
        const double step1 = j.value("dit_step1_ms", (res >= 1024) ? 1093.0 : 281.0);
        const double map_full = j.value("map_overhead_ms_full", 11.41);
        const double ov_eff = j.value("overlap_efficiency", 0.90);
        const int layers = j.value("num_layers", 28);
        const int coloc_b = j.value("colocated_ar_b", 0);

        ctrl::MorphStallEstimate est{};
        if (mode == "legacy_analytical") {
            est = ctrl::PerformanceAtlas::estimate_legacy_analytical(alpha, exp_b, bw, step1, map_full, ov_eff);
        } else if (mode == "pipeline_analytical") {
            est = ctrl::PerformanceAtlas::estimate_pipeline_analytical(
                alpha, post_evict, exp_b, bw, step1, map_full, ov_eff, layers);
        } else {
            est = atlas.estimate_morph_stall(fam, res, alpha, post_evict, exp_b, bw, step1, map_full, ov_eff, layers);
        }
        return {
            {"raw_h2d_ms", est.raw_h2d_ms},
            {"exposed_stall_ms", est.exposed_stall_ms},
            {"map_ms", est.map_ms},
            {"hidden_frac", est.hidden_frac},
            {"from_atlas", est.from_atlas},
            {"dit_step_stretch_factor", atlas.dit_step_stretch_factor(fam, res, coloc_b)},
        };
    }
    throw std::invalid_argument("ms_control_rpc_json: unknown op: " + op);
}

json dispatch_router_op(ctrl::DualPathMorphRouter& router, const std::string& op, const json& j) {
    if (op == "get_workers") {
        return workers_to_json(router.worker_states_snapshot());
    }
    if (op == "get_worker") {
        return router.get_worker_state(j.at("gpu_id").get<int>()).to_json();
    }
    if (op == "init_workers") {
        const auto roles = parse_int_map_t<std::string>(j, "roles");
        const auto alphas = parse_int_map_t<double>(j, "initial_alphas");
        const auto kv_frees = parse_int_map_t<int64_t>(j, "kv_free_bytes");
        return workers_to_json(router.init_workers(
            j.value("num_gpus", 8),
            [&](int g) { return roles.count(g) ? roles.at(g) : std::string("hybrid"); },
            alphas,
            kv_frees));
    }
    if (op == "set_worker_fields") {
        router.set_worker_state_fields(
            j.at("gpu_id").get<int>(),
            opt_field<double>(j, "expert_alpha"),
            opt_field<double>(j, "queue_wait_ms"),
            opt_field<int>(j, "active_h2d_transfers"),
            opt_field<int64_t>(j, "kv_free_bytes"),
            opt_field<int>(j, "p2p_concurrent_links"));
        return {{"ok", true}};
    }
    if (op == "update_telemetry") {
        router.update_worker_telemetry(
            j.at("gpu_id").get<int>(),
            opt_field<double>(j, "expert_alpha"),
            opt_field<int64_t>(j, "kv_free_bytes"),
            opt_field<int64_t>(j, "telemetry_seq"),
            nullptr);
        return {{"ok", true}};
    }
    if (op == "reserve_ar_queue") {
        router.reserve_ar_queue(j.at("gpu_id").get<int>(), j.value("est_ar_ms", 0.0));
        return {{"ok", true}};
    }
    if (op == "release_ar_queue") {
        router.release_ar_queue(j.at("gpu_id").get<int>(), j.value("est_ar_ms", 0.0));
        return {{"ok", true}};
    }
    if (op == "set_colocated_ar") {
        router.set_colocated_ar_count(j.at("gpu_id").get<int>(), j.value("count", 0));
        return {{"ok", true}};
    }
    if (op == "set_active_dit") {
        router.set_active_dit(
            j.at("gpu_id").get<int>(),
            j.value("resolution", 0),
            j.value("remaining_ms", 0.0));
        return {{"ok", true}};
    }
    if (op == "set_soft_roles") {
        std::map<int, std::string> roles = parse_int_map_t<std::string>(j, "roles");
        if (roles.empty() && j.is_object() && !j.contains("roles")) {
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (it.value().is_string()) roles[std::stoi(it.key())] = it.value().get<std::string>();
            }
        }
        router.set_soft_roles(roles);
        return {{"ok", true}};
    }
    if (op == "reserve_kv_bytes") {
        router.reserve_kv_bytes(j.at("gpu_id").get<int>(), j.value("reserved_kv_bytes", int64_t{0}), nullptr);
        return {{"ok", true}};
    }
    if (op == "release_kv_reservation") {
        router.release_kv_reservation(
            j.at("gpu_id").get<int>(),
            j.value("reserved_kv_bytes", int64_t{0}),
            opt_field<int64_t>(j, "latest_kv_free_bytes"),
            opt_field<int64_t>(j, "telemetry_seq"),
            nullptr);
        return {{"ok", true}};
    }
    if (op == "reserve_dit_queue") {
        router.reserve_dit_queue(j.at("gpu_id").get<int>(), j.value("est_dit_ms", 0.0), nullptr);
        return {{"ok", true}};
    }
    if (op == "release_dit_reservation") {
        router.release_dit_reservation(j.at("gpu_id").get<int>(), j.value("est_dit_ms", 0.0), nullptr);
        return {{"ok", true}};
    }
    if (op == "reassign_dit_reservation") {
        router.reassign_dit_reservation(
            j.at("old_gpu").get<int>(),
            j.at("new_gpu").get<int>(),
            j.value("est_dit_ms", 0.0),
            j.value("kv_bytes_to_move", int64_t{0}),
            j.value("release_kv_on_new", false),
            nullptr);
        return {{"ok", true}};
    }
    if (op == "crossover_kv_mib") {
        const double v = router.analytical_crossover_kv_mib(
            j.value("alpha", 0.50),
            j.value("gen_expert_bytes", int64_t{0}),
            j.value("dit_step1_ms", 0.0),
            j.value("src_gpu", 0),
            j.value("dst_gpu", 1));
        return {{"crossover_kv_mib", v}};
    }

    const bool has_ext = j.contains("workers") && j["workers"].is_object();
    std::map<int, ctrl::WorkerState> ext = has_ext ? parse_ext_workers(j["workers"]) : std::map<int, ctrl::WorkerState>{};
    if (op == "select_initial_gpu") {
        const int g = router.select_initial_gpu(
            j.value("num_gpus", 8),
            j.value("routing_mode", std::string("dual_path")),
            j.value("preemption_mode", std::string("layer_chunk")),
            j.value("static_und_ranks", std::vector<int>{}),
            j.value("modality_plan", std::string("ar_only")),
            has_ext ? &ext : nullptr,
            parse_int_map_t<bool>(j, "gpu_busy"),
            parse_int_map_t<int>(j, "active_dit_ranks"),
            parse_int_map_t<int>(j, "active_preemptions"),
            j.value("max_preemptions_per_gpu", 4),
            j.value("architecture", std::string("tight_mot")),
            parse_int_map_t<double>(j, "feasible_queue_wait_ms"),
            parse_int_map_t<int>(j, "active_dit_slo_critical"),
            parse_int_map_t<int>(j, "active_dit_height"));
        return {{"gpu_id", g}};
    }
    if (op == "select_static_gen_gpu") {
        const int g = router.select_static_gen_gpu(
            j.value("routing_mode", std::string("static_nccl_fission")),
            j.value("static_und_ranks", std::vector<int>{}),
            j.value("static_gen_ranks", std::vector<int>{}),
            j.value("src_und_gpu", 0),
            has_ext ? &ext : nullptr,
            parse_int_map_t<bool>(j, "gpu_busy"),
            j.value("required_kv_bytes", int64_t{64LL * ctrl::kMiB}));
        return {{"gpu_id", g}};
    }
    if (op == "select_oom_retry_gpu") {
        const int g = router.select_oom_retry_gpu(
            j.value("failed_gpu", 0),
            j.value("num_gpus", 8),
            j.value("routing_mode", std::string("dual_path")),
            j.value("static_und_ranks", std::vector<int>{}),
            has_ext ? &ext : nullptr,
            parse_int_map_t<bool>(j, "gpu_busy"));
        return {{"gpu_id", g}};
    }
    if (op == "decide") {
        const auto req = ctrl::CPTGRequestSpec::from_json(j.at("req"));
        return router.decide(req, has_ext ? &ext : nullptr, j.value("now_ms", 0.0)).to_json();
    }
    if (op == "plan_and_reserve") {
        const auto req = ctrl::CPTGRequestSpec::from_json(j.at("req"));
        const auto [dec, ship_mode] = router.plan_and_reserve_transition(
            j.value("routing_mode", std::string("dual_path")),
            j.value("static_und_ranks", std::vector<int>{}),
            j.value("static_gen_ranks", std::vector<int>{}),
            req,
            j.value("est_dit_ms", 0.0),
            has_ext ? &ext : nullptr,
            parse_int_map_t<bool>(j, "gpu_busy"),
            j.value("use_pacer", true),
            j.value("now_ms", 0.0),
            parse_int_map_t<double>(j, "feasible_queue_wait_ms"));
        json out = {{"decision", dec.to_json()}, {"ship_mode", ship_mode}};
        if (has_ext) out["workers"] = workers_to_json(ext);
        return out;
    }
    if (op == "route_batch") {
        std::vector<ctrl::CPTGRequestSpec> reqs;
        for (const auto& rj : j.at("requests")) reqs.push_back(ctrl::CPTGRequestSpec::from_json(rj));
        const auto decs = router.route_batch(reqs, parse_ext_workers(j.at("workers")), j.value("now_ms", 0.0));
        json arr = json::array();
        for (const auto& d : decs) arr.push_back(d.to_json());
        return arr;
    }
    throw std::invalid_argument("ms_router_op_json: unknown op: " + op);
}

json dispatch_ctrl_op(ctrl::MorphControlEngine& eng, const std::string& op, const json& j) {
    if (op == "observe_session_end") {
        eng.observe_session_end(j.value("session_id", std::string("")));
        return {{"ok", true}};
    }
    if (op == "causal_roundtrip_gamma") {
        return {{"gamma", eng.causal_roundtrip_gamma()}};
    }
    if (op == "plan_turn_transition") {
        const std::string sid = j.value("session_id", std::string(""));
        return eng.plan_turn_transition(
                      sid,
                      j.value("base_ctx_id", sid),
                      j.value("turn_idx", 0),
                      j.value("attempt", 0),
                      j.value("src_gpu", 0),
                      j.value("state_bytes", int64_t{0}),
                      j.value("modality_plan", std::string("dit_t2i")),
                      j.value("height", 512),
                      j.value("dit_steps", 20),
                      j.value("now_ms", 0.0),
                      parse_int_map_t<bool>(j, "gpu_busy"),
                      j.value("src_lock_held", false),
                      parse_int_map_t<double>(j, "feasible_queue_wait_ms"))
            .to_json();
    }
    throw std::invalid_argument("ms_ctrl_op_json: unknown op: " + op);
}

json dispatch_gpu_queue_op(ctrl::GpuWaitQueueScheduler& q, const std::string& op, const json& j) {
    if (op == "stats") {
        return q.stats().to_json();
    }
    if (op == "select") {
        std::vector<ctrl::GpuQueueWaiter> waiters;
        if (j.contains("waiters") && j["waiters"].is_array()) {
            waiters.reserve(j["waiters"].size());
            for (const auto& item : j["waiters"]) waiters.push_back(ctrl::GpuQueueWaiter::from_json(item));
        }
        const auto sel = q.select_and_pop(waiters, j.value("now_ms", 0.0), j.value("live_free_mem_bytes", int64_t{0}));
        json rem_j = json::array();
        for (const auto& w : waiters) rem_j.push_back(w.to_json());
        json sel_j = nullptr;
        if (sel.has_value()) {
            sel_j = {
                {"waiter_id", sel->waiter_id},
                {"chosen_index", sel->chosen_index},
                {"reordered", sel->reordered},
                {"memory_bypass", sel->memory_bypass},
                {"starvation_promoted", sel->starvation_promoted},
            };
        }
        return {{"selected", std::move(sel_j)}, {"remaining_waiters", std::move(rem_j)}, {"stats", q.stats().to_json()}};
    }
    throw std::invalid_argument("ms_gpu_queue_op_json: unknown op: " + op);
}

}  // namespace

extern "C" {

const char* ms_last_error(void) { return g_tls_error.c_str(); }
int ms_last_error_code(void) { return g_tls_error_code; }
void ms_free_cstr(char* p) { std::free(p); }
void ms_free_bytes(uint8_t* p) { std::free(p); }

// --- TriPoolVMM ---

ms_vmm_t* ms_vmm_create(const MsVmmConfigC* cfg) {
    return capi_try<ms_vmm_t*>(nullptr, [&]() -> ms_vmm_t* {
        if (!cfg) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_vmm_create: null cfg");
            return nullptr;
        }
        vmm::TriPoolVMMConfig c;
        c.device = cfg->device;
        c.super_pool_mib = cfg->super_pool_mib;
        c.fine_kv_pool_mib = cfg->fine_kv_pool_mib;
        c.super_handle_mib = cfg->super_handle_mib;
        c.transient_va_gib = cfg->transient_va_gib;
        c.kv_va_gib = cfg->kv_va_gib;
        c.allow_overflow = (cfg->allow_overflow != 0);
        c.simulated = (cfg->simulated != 0);
        c.materialize_sim_va = (cfg->materialize_sim_va != 0);
        c.kv_swap_high_watermark = (cfg->kv_swap_high_watermark > 0.0) ? cfg->kv_swap_high_watermark : 0.85;
        c.kv_swap_low_watermark = (cfg->kv_swap_low_watermark > 0.0) ? cfg->kv_swap_low_watermark : 0.65;
        c.kv_swap_min_idle_s = cfg->kv_swap_min_idle_s;
        c.max_pool_bytes = cfg->max_pool_bytes;
        c.prefer_kv_swap_over_expert_evict = (cfg->prefer_kv_swap_over_expert_evict != 0);
        c.kv_vmm_only = (cfg->kv_vmm_only != 0);
        return new ms_vmm_handle{vmm::TriPoolVMM::create(c)};
    });
}

void ms_vmm_destroy(ms_vmm_t* h) { delete h; }
int ms_vmm_shutdown(ms_vmm_t* h) {
    if (!h || !h->ptr) {
        clear_err();
        return 0;
    }
    return capi_vmm(h, "ms_vmm_shutdown: null handle", -1, [](auto& v) { return v.shutdown(); });
}
int ms_vmm_is_simulated(const ms_vmm_t* h) { return (h && h->ptr && h->ptr->is_simulated()) ? 1 : 0; }
int ms_vmm_device(const ms_vmm_t* h) { return (h && h->ptr) ? h->ptr->device() : 0; }

void ms_vmm_get_stats(ms_vmm_t* h, UnifiedVmmStatsC* out) {
    if (!out) {
        clear_err();
        set_err_code_msg(MS_ERR_INVALID_ARG, "ms_vmm_get_stats: null out");
        return;
    }
    if (!h || !h->ptr) {
        clear_err();
        set_err_code_msg(MS_ERR_INVALID_ARG, "ms_vmm_get_stats: null handle");
        std::memset(out, 0, sizeof(*out));
        return;
    }
    capi_handle_void(h, [&](auto& v) { v.get_stats(reinterpret_cast<vmm::UnifiedVmmStatsPod*>(out)); });
}
int ms_vmm_quick_pool_bytes(
    ms_vmm_t* h, uint64_t* out_pool_total_bytes, uint64_t* out_pool_free_bytes, uint64_t* out_kv_free_bytes) {
    if (!h || !h->ptr) {
        if (out_pool_total_bytes) *out_pool_total_bytes = 0;
        if (out_pool_free_bytes) *out_pool_free_bytes = 0;
        if (out_kv_free_bytes) *out_kv_free_bytes = 0;
    }
    return capi_vmm(h, "ms_vmm_quick_pool_bytes: null handle", -1, [&](auto& v) {
        return v.quick_pool_bytes(out_pool_total_bytes, out_pool_free_bytes, out_kv_free_bytes);
    });
}
void ms_vmm_reset_suite_stats(ms_vmm_t* h) {
    capi_handle_void(h, [](auto& v) { v.reset_suite_stats(); });
}
uint64_t ms_vmm_kv_free_bytes(ms_vmm_t* h, int for_dit, uint64_t extra_driver_free_bytes) {
    return capi_vmm(h, "ms_vmm_kv_free_bytes: null handle", uint64_t{0}, [&](auto& v) {
        return v.kv_free_bytes(for_dit != 0, extra_driver_free_bytes);
    });
}
uint64_t ms_vmm_sync_kv_free_bytes(ms_vmm_t* h, int for_dit, uint64_t extra_driver_free_bytes) {
    return capi_vmm(h, "ms_vmm_sync_kv_free_bytes: null handle", uint64_t{0}, [&](auto& v) {
        return v.sync_kv_free_bytes(for_dit != 0, extra_driver_free_bytes);
    });
}

void ms_vmm_scope_begin(ms_vmm_t* h) {
    capi_handle_void(h, [](auto& v) { v.scope_begin(); });
}
int ms_vmm_scope_end(ms_vmm_t* h, void* stream) {
    return capi_vmm(h, "ms_vmm_scope_end: null handle", -1, [&](auto& v) { return v.scope_end(stream); });
}
void* ms_vmm_transient_alloc(ms_vmm_t* h, ssize_t size, void* stream) {
    return capi_vmm<void*>(
        h, "ms_vmm_transient_alloc: null handle", nullptr, [&](auto& v) { return v.transient_alloc(size, stream); });
}
void ms_vmm_transient_free(ms_vmm_t* h, void* ptr, ssize_t size, void* stream) {
    capi_handle_void(h, [&](auto& v) { v.transient_free(ptr, size, stream); });
}

uint64_t ms_vmm_kv_va_base(ms_vmm_t* h) {
    return capi_vmm(h, "ms_vmm_kv_va_base: null handle", uint64_t{0}, [](auto& v) { return v.kv_va_base(); });
}
int32_t ms_vmm_kv_alloc_page(ms_vmm_t* h) {
    return capi_vmm(h, "ms_vmm_kv_alloc_page: null handle", int32_t{-1}, [](auto& v) { return v.kv_alloc_page(); });
}
int ms_vmm_kv_free_page(ms_vmm_t* h, int32_t slot_idx, void* stream) {
    return capi_vmm(h, "ms_vmm_kv_free_page: null handle", -1, [&](auto& v) { return v.kv_free_page(slot_idx, stream); });
}

uint64_t ms_vmm_kv_session_create(ms_vmm_t* h) {
    return capi_vmm(h, "ms_vmm_kv_session_create: null handle", uint64_t{0}, [](auto& v) { return v.kv_session_create(); });
}
void ms_vmm_kv_session_destroy(ms_vmm_t* h, uint64_t session_id) {
    capi_handle_void(h, [&](auto& v) { v.kv_session_destroy(session_id); });
}
void ms_vmm_kv_session_touch(ms_vmm_t* h, uint64_t session_id) {
    capi_handle_void(h, [&](auto& v) { v.kv_session_touch(session_id); });
}
void ms_vmm_kv_session_set_pinned(ms_vmm_t* h, uint64_t session_id, int pinned) {
    capi_handle_void(h, [&](auto& v) { v.kv_session_set_pinned(session_id, pinned != 0); });
}
int ms_vmm_kv_session_mark_active(ms_vmm_t* h, uint64_t session_id, void* stream) {
    return capi_vmm(h, "ms_vmm_kv_session_mark_active: null handle", -1, [&](auto& v) {
        return v.kv_session_mark_active(session_id, stream);
    });
}
size_t ms_vmm_kv_session_mark_thinking(
    ms_vmm_t* h, uint64_t session_id, const int32_t* region_ids,
    const size_t* valid_bytes, size_t num_regions, int trigger_watermark, void* stream) {
    return capi_vmm(h, "ms_vmm_kv_session_mark_thinking: null handle", size_t{0}, [&](auto& v) {
        return v.kv_session_mark_thinking(session_id, region_ids, valid_bytes, num_regions, trigger_watermark != 0, stream);
    });
}
size_t ms_vmm_reclaim_thinking_kv_bytes_multi(
    ms_vmm_t* h, size_t target_reclaim_bytes, int sync,
    const uint64_t* exclude_session_ids, size_t num_excludes, void* stream) {
    return capi_vmm(h, "ms_vmm_reclaim_thinking_kv_bytes_multi: null handle", size_t{0}, [&](auto& v) {
        return v.reclaim_thinking_kv_bytes_multi(target_reclaim_bytes, sync != 0, exclude_session_ids, num_excludes, stream);
    });
}
size_t ms_vmm_maybe_evict_watermark_multi(
    ms_vmm_t* h, int sync, const uint64_t* exclude_session_ids, size_t num_excludes,
    size_t extra_needed_bytes, int for_dit, void* stream) {
    return capi_vmm(h, "ms_vmm_maybe_evict_watermark_multi: null handle", size_t{0}, [&](auto& v) {
        return v.maybe_evict_thinking_kv_on_high_watermark_multi(
            sync != 0, exclude_session_ids, num_excludes, extra_needed_bytes, for_dit != 0, stream);
    });
}

int32_t ms_vmm_kv_region_alloc(ms_vmm_t* h, size_t max_va_bytes, uint64_t session_id) {
    return capi_vmm(h, "ms_vmm_kv_region_alloc: null handle", int32_t{-1}, [&](auto& v) {
        return v.kv_region_alloc(max_va_bytes, session_id);
    });
}
uint64_t ms_vmm_kv_region_ensure(ms_vmm_t* h, int32_t region_id, size_t needed_bytes, void* stream) {
    return capi_vmm(h, "ms_vmm_kv_region_ensure: null handle", uint64_t{0}, [&](auto& v) {
        return v.kv_region_ensure(region_id, needed_bytes, stream);
    });
}
uint64_t ms_vmm_kv_region_va(ms_vmm_t* h, int32_t region_id) {
    return capi_vmm(h, "ms_vmm_kv_region_va: null handle", uint64_t{0}, [&](auto& v) {
        return v.kv_region_va(region_id);
    });
}
size_t ms_vmm_kv_region_mapped_bytes(ms_vmm_t* h, int32_t region_id) {
    return capi_vmm(h, "ms_vmm_kv_region_mapped_bytes: null handle", size_t{0}, [&](auto& v) {
        return v.kv_region_mapped_bytes(region_id);
    });
}
int ms_vmm_kv_region_free(ms_vmm_t* h, int32_t region_id, void* stream) {
    return capi_vmm(h, "ms_vmm_kv_region_free: null handle", -1, [&](auto& v) {
        return v.kv_region_free(region_id, stream);
    });
}
int ms_vmm_kv_regions_free_batch(ms_vmm_t* h, const int32_t* region_ids, size_t count, void* stream) {
    return capi_vmm(h, "ms_vmm_kv_regions_free_batch: null handle", -1, [&](auto& v) {
        return v.kv_regions_free_batch(region_ids, count, stream);
    });
}
int ms_vmm_kv_region_set_evictable(
    ms_vmm_t* h, int32_t region_id, int evictable, size_t valid_bytes, void* compute_stream) {
    return capi_vmm(h, "ms_vmm_kv_region_set_evictable: null handle", -1, [&](auto& v) {
        return v.kv_region_set_evictable(region_id, evictable, valid_bytes, compute_stream);
    });
}
int ms_vmm_kv_region_swap_out_async(ms_vmm_t* h, int32_t region_id, size_t valid_bytes, void* compute_stream) {
    return capi_vmm(h, "ms_vmm_kv_region_swap_out_async: null handle", -1, [&](auto& v) {
        return v.kv_region_swap_out_async(region_id, valid_bytes, compute_stream);
    });
}
int ms_vmm_kv_region_swap_in_async(ms_vmm_t* h, int32_t region_id, void* target_stream) {
    return capi_vmm(h, "ms_vmm_kv_region_swap_in_async: null handle", -1, [&](auto& v) {
        return v.kv_region_swap_in_async(region_id, target_stream);
    });
}
int ms_vmm_kv_region_is_swapped(ms_vmm_t* h, int32_t region_id) {
    return capi_vmm(h, "ms_vmm_kv_region_is_swapped: null handle", 0, [&](auto& v) {
        return v.kv_region_is_swapped(region_id);
    });
}
int ms_vmm_kv_session_any_swapped(ms_vmm_t* h, uint64_t session_id) {
    return capi_vmm(h, "ms_vmm_kv_session_any_swapped: null handle", 0, [&](auto& v) {
        return v.kv_session_any_swapped(session_id);
    });
}
size_t ms_vmm_kv_region_swapped_bytes(ms_vmm_t* h, int32_t region_id) {
    return capi_vmm(h, "ms_vmm_kv_region_swapped_bytes: null handle", size_t{0}, [&](auto& v) {
        return v.kv_region_swapped_bytes(region_id);
    });
}
int ms_vmm_kv_region_host_swap_view(
    ms_vmm_t* h, int32_t region_id, uint64_t* out_host_ptr, size_t* out_valid_bytes) {
    return capi_vmm(h, "ms_vmm_kv_region_host_swap_view: null handle", -1, [&](auto& v) {
        return v.kv_region_host_swap_view(region_id, out_host_ptr, out_valid_bytes);
    });
}
int ms_vmm_kv_flush_swaps(ms_vmm_t* h) {
    return capi_vmm(h, "ms_vmm_kv_flush_swaps: null handle", -1, [](auto& v) { return v.kv_flush_swaps(); });
}

int ms_vmm_expert_register(
    ms_vmm_t* h, int num_layers, size_t layer_stride_mib, void* host_pinned_base, size_t host_bytes) {
    return capi_vmm(h, "ms_vmm_expert_register: null handle", -1, [&](auto& v) {
        return v.expert_register(num_layers, layer_stride_mib, host_pinned_base, host_bytes);
    });
}
int ms_vmm_expert_register_variable(
    ms_vmm_t* h, int num_layers, const size_t* layer_strides_mib, void* host_pinned_base, size_t host_bytes) {
    return capi_vmm(h, "ms_vmm_expert_register_variable: null handle", -1, [&](auto& v) {
        return v.expert_register_variable(num_layers, layer_strides_mib, host_pinned_base, host_bytes);
    });
}
uint64_t ms_vmm_expert_layer_va(ms_vmm_t* h, int expert_id, int layer_idx) {
    return capi_vmm(h, "ms_vmm_expert_layer_va: null handle", uint64_t{0}, [&](auto& v) {
        return v.expert_layer_va(expert_id, layer_idx);
    });
}
size_t ms_vmm_expert_layer_stride_bytes(ms_vmm_t* h, int expert_id) {
    return capi_vmm(h, "ms_vmm_expert_layer_stride_bytes: null handle", size_t{0}, [&](auto& v) {
        return v.expert_layer_stride_bytes(expert_id);
    });
}
size_t ms_vmm_expert_layer_stride_bytes_at(ms_vmm_t* h, int expert_id, int layer_idx) {
    return capi_vmm(h, "ms_vmm_expert_layer_stride_bytes_at: null handle", size_t{0}, [&](auto& v) {
        return v.expert_layer_stride_bytes_at(expert_id, layer_idx);
    });
}
int ms_vmm_expert_set_pinned(ms_vmm_t* h, int expert_id, int pinned) {
    return capi_vmm(h, "ms_vmm_expert_set_pinned: null handle", -1, [&](auto& v) {
        return v.expert_set_pinned(expert_id, pinned);
    });
}
int ms_vmm_expert_set_host_mirror(ms_vmm_t* h, int expert_id, void* host_pinned_base, size_t host_bytes) {
    return capi_vmm(h, "ms_vmm_expert_set_host_mirror: null handle", -1, [&](auto& v) {
        return v.expert_set_host_mirror(expert_id, host_pinned_base, host_bytes);
    });
}
int ms_vmm_expert_set_layer_used_bytes(ms_vmm_t* h, int expert_id, int layer_idx, size_t used_bytes) {
    return capi_vmm(h, "ms_vmm_expert_set_layer_used_bytes: null handle", -1, [&](auto& v) {
        return v.expert_set_layer_used_bytes(expert_id, layer_idx, used_bytes);
    });
}
int ms_vmm_expert_load_layers_sync(ms_vmm_t* h, int expert_id, int start_layer, int end_layer_exclusive) {
    return capi_vmm(h, "ms_vmm_expert_load_layers_sync: null handle", -1, [&](auto& v) {
        return v.expert_load_layers_sync(expert_id, start_layer, end_layer_exclusive);
    });
}
int ms_vmm_expert_prefetch_async(ms_vmm_t* h, int expert_id, int start_layer, int end_layer_exclusive) {
    return capi_vmm(h, "ms_vmm_expert_prefetch_async: null handle", -1, [&](auto& v) {
        return v.expert_prefetch_async(expert_id, start_layer, end_layer_exclusive);
    });
}
int ms_vmm_expert_wait_layer(ms_vmm_t* h, int expert_id, int layer_idx, void* compute_stream) {
    return capi_vmm(h, "ms_vmm_expert_wait_layer: null handle", -1, [&](auto& v) {
        return v.expert_wait_layer(expert_id, layer_idx, compute_stream);
    });
}
int ms_vmm_expert_sync_h2d(ms_vmm_t* h, int expert_id) {
    return capi_vmm(h, "ms_vmm_expert_sync_h2d: null handle", -1, [&](auto& v) {
        return v.expert_sync_h2d(expert_id);
    });
}
size_t ms_vmm_coalesce_fine_to_super(ms_vmm_t* h, size_t max_super) {
    return capi_vmm(h, "ms_vmm_coalesce_fine_to_super: null handle", size_t{0}, [&](auto& v) {
        return v.coalesce_fine_to_super(max_super == 0 ? SIZE_MAX : max_super);
    });
}
uint64_t ms_vmm_fine_to_super_coalesces(ms_vmm_t* h) {
    return capi_vmm(h, "ms_vmm_fine_to_super_coalesces: null handle", uint64_t{0}, [](auto& v) {
        return v.fine_to_super_coalesces();
    });
}
size_t ms_vmm_release_free_overflow(ms_vmm_t* h, size_t target_bytes) {
    return capi_vmm(h, "ms_vmm_release_free_overflow: null handle", size_t{0}, [&](auto& v) {
        return v.release_free_overflow_to_driver(target_bytes == 0 ? SIZE_MAX : target_bytes);
    });
}
int ms_vmm_expert_evict_range(ms_vmm_t* h, int expert_id, int start_layer, int end_layer_exclusive, void* stream) {
    return capi_vmm(h, "ms_vmm_expert_evict_range: null handle", -1, [&](auto& v) {
        return v.expert_evict_range(expert_id, start_layer, end_layer_exclusive, stream);
    });
}
int ms_vmm_expert_is_resident(ms_vmm_t* h, int expert_id, int layer_idx) {
    return capi_vmm(h, "ms_vmm_expert_is_resident: null handle", 0, [&](auto& v) {
        return v.expert_is_resident(expert_id, layer_idx);
    });
}
int ms_vmm_expert_resident_count(ms_vmm_t* h, int expert_id) {
    return capi_vmm(h, "ms_vmm_expert_resident_count: null handle", 0, [&](auto& v) {
        return v.expert_resident_count(expert_id);
    });
}
size_t ms_vmm_ensure_expert_headroom(
    ms_vmm_t* h, int expert_id, size_t needed_bytes,
    const uint64_t* exclude_session_ids, size_t num_excludes, void* stream) {
    return capi_vmm(h, "ms_vmm_ensure_expert_headroom: null handle", size_t{0}, [&](auto& v) {
        return v.ensure_expert_headroom(expert_id, needed_bytes, exclude_session_ids, num_excludes, stream);
    });
}

int ms_cuda_memcpy_htod(int device, uint64_t dst_va, const void* src_host, size_t nbytes) {
    if (nbytes == 0) {
        clear_err();
        return 0;
    }
    if (!src_host) {
        clear_err();
        set_err_code_msg(MS_ERR_INVALID_ARG, "ms_cuda_memcpy_htod: null src_host");
        return -1;
    }
    return cuda_memcpy_ctx(device, "ms_cuda_memcpy_htod", [&](auto& drv) {
        return drv.cuMemcpyHtoD(static_cast<CUdeviceptr>(dst_va), src_host, nbytes);
    });
}

int ms_cuda_memcpy_dtoh(int device, void* dst_host, uint64_t src_va, size_t nbytes) {
    if (nbytes == 0) {
        clear_err();
        return 0;
    }
    if (!dst_host) {
        clear_err();
        set_err_code_msg(MS_ERR_INVALID_ARG, "ms_cuda_memcpy_dtoh: null dst_host");
        return -1;
    }
    return cuda_memcpy_ctx(device, "ms_cuda_memcpy_dtoh", [&](auto& drv) {
        return drv.cuMemcpyDtoH(dst_host, static_cast<CUdeviceptr>(src_va), nbytes);
    });
}

// --- PyTorch `CUDAPluggableAllocator` Entrypoints ---

void* tripool_alloc(ssize_t size, int device, void* stream) {
    vmm::clear_vmm_tls_error();
    return capi_try<void*>(nullptr, [&]() -> void* {
        auto inst = vmm::TriPoolVMM::active_device_instance(device);
        if (!inst) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "tripool_alloc: no active TriPoolVMM for device");
            return nullptr;
        }
        void* p = inst->transient_alloc(size, stream);
        sync_vmm_tls_err();
        return p;
    });
}

void tripool_free(void* ptr, ssize_t size, int device, void* stream) {
    try {
        auto inst = vmm::TriPoolVMM::active_device_instance(device);
        if (inst) inst->transient_free(ptr, size, stream);
    } catch (...) {
        capture_current_exception();
    }
}

// --- NumaMemfdMirror ---

ms_mirror_t* ms_mirror_create(
    size_t nbytes, int numa_node, const char* name, const void* populate_data, size_t populate_len) {
    return capi_try<ms_mirror_t*>(nullptr, [&]() {
        auto m = rt::NumaMemfdMirror::create(
            nbytes, numa_node, name ? name : "morphserve_expert", populate_data, populate_len);
        return new ms_mirror_handle{std::move(m)};
    });
}

ms_mirror_t* ms_mirror_attach_proc_fd(int owner_pid, int owner_fd, size_t nbytes, int numa_node) {
    return capi_try<ms_mirror_t*>(nullptr, [&]() {
        return new ms_mirror_handle{rt::NumaMemfdMirror::attach_proc_fd(owner_pid, owner_fd, nbytes, numa_node)};
    });
}

void ms_mirror_destroy(ms_mirror_t* m) { delete m; }
void ms_mirror_close(ms_mirror_t* m) {
    if (m && m->ptr) m->ptr->close();
}

int ms_mirror_info(const ms_mirror_t* m, MsMirrorInfoC* out) {
    clear_err();
    if (!m || !m->ptr || !out) {
        set_err_code_msg(MS_ERR_INVALID_ARG, "ms_mirror_info: null handle or out");
        return -1;
    }
    const auto& mr = *m->ptr;
    out->ptr = mr.ptr_u64();
    out->nbytes = mr.nbytes();
    out->fd = mr.fd();
    out->numa_node = mr.numa_node();
    out->inode = mr.inode();
    out->numa_bound = mr.numa_bound() ? 1 : 0;
    out->is_pinned = mr.pinned() ? 1 : 0;
    return 0;
}

int ms_mirror_pin_cuda_ex(ms_mirror_t* m, int simulated) {
    return capi_handle(m, "ms_mirror_pin_cuda_ex: null handle", -1, [&](auto& mr) {
        mr.pin_cuda(simulated != 0);
        return 0;
    });
}
void ms_mirror_unpin_cuda(ms_mirror_t* m) {
    if (m && m->ptr) m->ptr->unpin_cuda();
}
double ms_mirror_stream_h2d_gbps(
    ms_mirror_t* m, uint64_t dst_dev_ptr, size_t dst_nbytes, size_t chunk_bytes, void* cuda_stream) {
    return capi_handle(m, "ms_mirror_stream_h2d_gbps: null handle", -1.0, [&](auto& mr) {
        return mr.stream_h2d_chunks_gbps(dst_dev_ptr, dst_nbytes, chunk_bytes, cuda_stream);
    });
}
int ms_mirror_write(ms_mirror_t* m, size_t offset, const void* src, size_t len) {
    return capi_handle(m, "ms_mirror_write: null handle", -1, [&](auto& mr) {
        mr.write_bytes(offset, src, len);
        return 0;
    });
}
int ms_mirror_read(const ms_mirror_t* m, size_t offset, void* dst, size_t len) {
    return capi_handle(m, "ms_mirror_read: null handle", -1, [&](const auto& mr) {
        mr.read_bytes(offset, dst, len);
        return 0;
    });
}

// --- HalfNodeH2DPacer ---

ms_pacer_t* ms_pacer_create(
    const int* gpu_ids, const int* group_ids, size_t count, int max_concurrent_per_half, const char* lock_dir) {
    return capi_try<ms_pacer_t*>(nullptr, [&]() -> ms_pacer_t* {
        if (count > 0 && (!gpu_ids || !group_ids)) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_pacer_create: null gpu_ids or group_ids with non-zero count");
            return nullptr;
        }
        std::unordered_map<int, int> gmap;
        for (size_t i = 0; i < count; ++i) gmap[gpu_ids[i]] = group_ids[i];
        return new ms_pacer_handle{std::make_shared<rt::HalfNodeH2DPacer>(
            std::move(gmap), max_concurrent_per_half, lock_dir ? lock_dir : "/tmp/morphserve_h2d_locks")};
    });
}

void ms_pacer_destroy(ms_pacer_t* p) { delete p; }
double ms_pacer_predicted_wait_ms(const ms_pacer_t* p, int gpu_id, double now_ms) {
    return capi_handle(p, "ms_pacer_predicted_wait_ms: null handle", -1.0, [&](const auto& pc) {
        return pc.predicted_wait_ms(gpu_id, now_ms);
    });
}
double ms_pacer_reserve_slot(ms_pacer_t* p, int gpu_id, double duration_ms, double now_ms) {
    return capi_handle(p, "ms_pacer_reserve_slot: null handle", -1.0, [&](auto& pc) {
        return pc.reserve_slot(gpu_id, duration_ms, now_ms);
    });
}
void ms_pacer_reset_slots(ms_pacer_t* p) {
    capi_handle_void(p, [](auto& pc) { pc.reset_analytical_slots(); });
}
void ms_pacer_acquire_thread(ms_pacer_t* p, int gpu_id) {
    capi_handle_void(p, [&](auto& pc) { pc.acquire_thread_slot(gpu_id); });
}
void ms_pacer_release_thread(ms_pacer_t* p, int gpu_id) {
    capi_handle_void(p, [&](auto& pc) { pc.release_thread_slot(gpu_id); });
}
int ms_pacer_acquire_process_flock(ms_pacer_t* p, int gpu_id, int* out_group_id) {
    return capi_handle(p, "ms_pacer_acquire_process_flock: null handle", -1, [&](auto& pc) {
        return pc.acquire_process_flock(gpu_id, out_group_id);
    });
}
void ms_pacer_release_process_flock(int fd) { rt::HalfNodeH2DPacer::release_process_flock(fd); }

// --- PeerByteTransport ---

int ms_nccl_generate_uid(const char* hint_lib_path, uint8_t out_uid_128[128]) {
    return capi_try(-1, [&]() -> int {
        if (!out_uid_128) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_nccl_generate_uid: null output buffer");
            return -1;
        }
        const auto v = rt::NcclPeerAdapter::generate_unique_id(hint_lib_path);
        std::memcpy(out_uid_128, v.data(), 128);
        return 0;
    });
}

ms_transport_t* ms_nccl_create(
    int rank, int world_size, const uint8_t uid_128[128], int device_index, const char* hint_lib_path) {
    return capi_try<ms_transport_t*>(nullptr, [&]() {
        return new ms_transport_handle{
            std::make_unique<rt::NcclPeerAdapter>(rank, world_size, uid_128, device_index, hint_lib_path)};
    });
}

ms_transport_t* ms_tcp_create(int rank, int world_size, const char* bind_host) {
    return capi_try<ms_transport_t*>(nullptr, [&]() {
        return new ms_transport_handle{
            std::make_unique<rt::TcpPeerAdapter>(rank, world_size, bind_host ? bind_host : "127.0.0.1")};
    });
}

int ms_tcp_bound_port(const ms_transport_t* t) {
    if (!t || !t->ptr) return -1;
    const auto* tcp = dynamic_cast<const rt::TcpPeerAdapter*>(t->ptr.get());
    return tcp ? tcp->bound_port() : -1;
}

int ms_tcp_set_peer(ms_transport_t* t, int peer_rank, const char* host, int port) {
    return capi_handle(t, "ms_tcp_set_peer: null handle", -1, [&](auto& tp) -> int {
        if (!host) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_tcp_set_peer: null host");
            return -1;
        }
        auto* tcp = dynamic_cast<rt::TcpPeerAdapter*>(&tp);
        if (!tcp) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_tcp_set_peer: transport is not a TcpPeerAdapter");
            return -1;
        }
        tcp->set_peer_endpoint(peer_rank, host, port);
        return 0;
    });
}

ms_mem_bus_t* ms_mem_bus_create(int world_size) {
    return capi_try<ms_mem_bus_t*>(nullptr, [&]() {
        return new ms_mem_bus_handle{std::make_shared<rt::InMemoryTransportBus>(world_size)};
    });
}
void ms_mem_bus_destroy(ms_mem_bus_t* b) { delete b; }

ms_transport_t* ms_mem_bus_endpoint(ms_mem_bus_t* b, int rank) {
    return capi_handle<ms_mem_bus_t, ms_transport_t*>(b, "ms_mem_bus_endpoint: null handle", nullptr, [&](auto& bus) {
        return new ms_transport_handle{bus.create_endpoint(rank)};
    });
}

int ms_mem_bus_put_shm(ms_mem_bus_t* b, const char* name, const void* data, size_t nbytes) {
    return capi_handle(b, "ms_mem_bus_put_shm: null handle", -1, [&](auto& bus) -> int {
        if (!name) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_mem_bus_put_shm: null name");
            return -1;
        }
        bus.put_shm(name, data, nbytes);
        return 0;
    });
}

size_t ms_mem_bus_pop_shm_size(ms_mem_bus_t* b, const char* name, uint8_t** out_buf) {
    if (out_buf) *out_buf = nullptr;
    return capi_handle(b, "ms_mem_bus_pop_shm_size: null handle", size_t{0}, [&](auto& bus) -> size_t {
        if (!name) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_mem_bus_pop_shm_size: null name");
            return 0;
        }
        auto vec = bus.pop_shm(name);
        if (vec.empty()) return 0;
        if (out_buf) {
            auto* mem = static_cast<uint8_t*>(std::malloc(vec.size()));
            if (!mem) throw std::bad_alloc();
            std::memcpy(mem, vec.data(), vec.size());
            *out_buf = mem;
        }
        return vec.size();
    });
}

double ms_transport_send(
    ms_transport_t* t, const void* src_ptr, size_t nbytes, int dst_rank, void* cuda_stream, int sync_stream) {
    return capi_handle(t, "ms_transport_send: null handle", -1.0, [&](auto& tp) {
        return tp.send_bytes(src_ptr, nbytes, dst_rank, cuda_stream, sync_stream != 0);
    });
}

int ms_transport_recv(
    ms_transport_t* t, void* dst_ptr, size_t nbytes, int src_rank, void* cuda_stream, int sync_stream,
    size_t* out_actual_bytes, double* out_elapsed_ms) {
    return capi_handle(t, "ms_transport_recv: null handle", -1, [&](auto& tp) {
        const auto [actual, ms] = tp.recv_bytes(dst_ptr, nbytes, src_rank, cuda_stream, sync_stream != 0);
        if (out_actual_bytes) *out_actual_bytes = actual;
        if (out_elapsed_ms) *out_elapsed_ms = ms;
        return 0;
    });
}
int ms_transport_wait_event(ms_transport_t* t, void* cu_event, void* cuda_stream) {
    return capi_handle(t, "ms_transport_wait_event: null handle", -1, [&](auto& tp) {
        return tp.wait_cuda_event(cu_event, cuda_stream);
    });
}
int ms_transport_record_event(ms_transport_t* t, void* cu_event, void* cuda_stream) {
    return capi_handle(t, "ms_transport_record_event: null handle", -1, [&](auto& tp) {
        return tp.record_cuda_event(cu_event, cuda_stream);
    });
}
int ms_transport_sync_stream(ms_transport_t* t, void* cuda_stream) {
    return capi_handle(t, "ms_transport_sync_stream: null handle", -1, [&](auto& tp) {
        return tp.sync_transfer_stream(cuda_stream);
    });
}
void ms_transport_close(ms_transport_t* t) {
    if (t && t->ptr) t->ptr->close();
}
void ms_transport_destroy(ms_transport_t* t) { delete t; }

// --- PreemptEdfController ---

ms_edf_t* ms_edf_create(
    int num_layers, double tpot_slo_ms, double guard_ms,
    double init_layer_ms, double init_ar_step_ms, int max_microbatch_cap) {
    return capi_try<ms_edf_t*>(nullptr, [&]() {
        return new ms_edf_handle{ctrl::PreemptEdfController(
            num_layers, tpot_slo_ms, guard_ms, init_layer_ms, init_ar_step_ms, max_microbatch_cap)};
    });
}
void ms_edf_destroy(ms_edf_t* e) { delete e; }
void ms_edf_set_state(
    ms_edf_t* e, double tpot_slo_ms, double guard_ms,
    double ema_layer_ms, double ema_ar_step_ms, int max_microbatch_cap) {
    clear_err();
    if (!e) return;
    try {
        e->ctrl.set_tpot_slo_ms(tpot_slo_ms);
        e->ctrl.set_guard_ms(guard_ms);
        e->ctrl.set_ema_layer_ms(ema_layer_ms);
        e->ctrl.set_ema_ar_step_ms(ema_ar_step_ms);
        e->ctrl.set_max_microbatch_cap(max_microbatch_cap);
    } catch (...) {
        capture_current_exception();
    }
}
void ms_edf_get_emas(const ms_edf_t* e, double* out_ema_layer_ms, double* out_ema_ar_step_ms) {
    clear_err();
    if (!e) return;
    try {
        if (out_ema_layer_ms) *out_ema_layer_ms = e->ctrl.ema_layer_ms();
        if (out_ema_ar_step_ms) *out_ema_ar_step_ms = e->ctrl.ema_ar_step_ms();
    } catch (...) {
        capture_current_exception();
    }
}
int ms_edf_adaptive_chunk_layers(const ms_edf_t* e, double override_tpot_slo_ms) {
    return capi_try(1, [&]() { return e ? e->ctrl.compute_adaptive_chunk_layers(override_tpot_slo_ms, 1) : 1; });
}
int ms_edf_adaptive_chunk_layers_for_width(const ms_edf_t* e, double override_tpot_slo_ms, int active_batch_width) {
    return capi_try(1, [&]() { return e ? e->ctrl.compute_adaptive_chunk_layers(override_tpot_slo_ms, active_batch_width) : 1; });
}
double ms_edf_record_layer(ms_edf_t* e, double layer_dt_ms) {
    return capi_try(0.0, [&]() { return e ? e->ctrl.record_layer_sample(layer_dt_ms) : 0.0; });
}
double ms_edf_record_ar_batch(ms_edf_t* e, double batch_dt_ms) {
    return capi_try(0.0, [&]() { return e ? e->ctrl.record_ar_batch_sample(batch_dt_ms) : 0.0; });
}
double ms_edf_record_ar_batch_width(ms_edf_t* e, double batch_dt_ms, int batch_width) {
    return capi_try(0.0, [&]() { return e ? e->ctrl.record_ar_batch_sample_width(batch_dt_ms, batch_width) : 0.0; });
}
double ms_edf_predicted_ar_step_ms(const ms_edf_t* e, int batch_width) {
    return capi_try(0.0, [&]() { return e ? e->ctrl.predicted_ar_step_ms(batch_width) : 0.0; });
}
int ms_edf_should_yield(const ms_edf_t* e, double now_s, double earliest_deadline_s, double next_unit_ms) {
    return capi_try(0, [&]() { return (e && e->ctrl.should_yield_now(now_s, earliest_deadline_s, next_unit_ms, 1)) ? 1 : 0; });
}
int ms_edf_should_yield_for_width(
    const ms_edf_t* e, double now_s, double earliest_deadline_s, double next_unit_ms, int active_batch_width) {
    return capi_try(0, [&]() {
        return (e && e->ctrl.should_yield_now(now_s, earliest_deadline_s, next_unit_ms, active_batch_width)) ? 1 : 0;
    });
}
int ms_edf_select_microbatch(
    const ms_edf_t* e, double now_s, const double* deadlines_s, size_t num_tasks, int force_all_urgent,
    size_t* out_due_indices, size_t* out_due_count, size_t* out_deferred_indices, size_t* out_deferred_count) {
    return capi_try(-1, [&]() -> int {
        if (!e) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_edf_select_microbatch: null handle");
            return -1;
        }
        if (num_tasks > 0 && !deadlines_s) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_edf_select_microbatch: null deadlines_s with num_tasks > 0");
            return -1;
        }
        std::vector<size_t> due, def;
        e->ctrl.select_edf_microbatch(now_s, deadlines_s, num_tasks, force_all_urgent != 0, due, def);
        if (out_due_count) *out_due_count = due.size();
        if (out_deferred_count) *out_deferred_count = def.size();
        if (out_due_indices && !due.empty()) std::memcpy(out_due_indices, due.data(), due.size() * sizeof(size_t));
        if (out_deferred_indices && !def.empty()) std::memcpy(out_deferred_indices, def.data(), def.size() * sizeof(size_t));
        return 0;
    });
}

// --- Unified Deep JSON RPC Entrypoints ---

char* ms_control_rpc_json(const char* op, const char* req_json) {
    return capi_try<char*>(nullptr, [&]() -> char* {
        if (!op || !op[0]) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_control_rpc_json: null or empty op");
            return nullptr;
        }
        return dup_json_str(dispatch_control_rpc(std::string(op), parse_json_obj(req_json)));
    });
}

ms_router_t* ms_router_create(const char* topology_json, ms_pacer_t* opt_pacer, const char* opts_json) {
    return capi_try<ms_router_t*>(nullptr, [&]() {
        const auto topo = (topology_json && topology_json[0])
                              ? ctrl::ClusterTopologyProfile::from_json(json::parse(topology_json))
                              : ctrl::ClusterTopologyProfile::a100_pcie_8gpu_default();
        const auto opts = parse_json_obj(opts_json);
        auto op_prof = (opts.contains("operator_profile") && opts["operator_profile"].is_object())
                           ? ctrl::OperatorLatencyProfile::from_json(opts["operator_profile"])
                           : ctrl::default_operator_profile();
        auto atlas = (opts.contains("performance_atlas") && opts["performance_atlas"].is_object())
                         ? ctrl::PerformanceAtlas::from_json(opts["performance_atlas"])
                         : ctrl::PerformanceAtlas::a100_default();
        return new ms_router_handle{std::make_shared<ctrl::DualPathMorphRouter>(
            topo,
            opt_pacer ? opt_pacer->ptr : nullptr,
            op_prof,
            opt_field<double>(opts, "state_handoff_ms"),
            opts.value("map_overhead_ms_full", 12.0),
            opts.value("overlap_efficiency", 0.90),
            opts.value("allow_cross_half_state_ship", true),
            opts.value("allow_inter_node_state_ship", true),
            opts.value("max_inter_node_state_bytes", int64_t{128LL * ctrl::kMiB}),
            opts.value("cost_model_mode", std::string("pipeline_analytical")),
            std::move(atlas))};
    });
}
void ms_router_destroy(ms_router_t* r) { delete r; }
char* ms_router_op_json(ms_router_t* r, const char* op, const char* req_json) {
    return capi_handle<ms_router_t, char*>(r, "ms_router_op_json: null handle", nullptr, [&](auto& router) -> char* {
        if (!op || !op[0]) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_router_op_json: null or empty op");
            return nullptr;
        }
        return dup_json_str(dispatch_router_op(router, std::string(op), parse_json_obj(req_json)));
    });
}

ms_ctrl_t* ms_ctrl_create(const char* policy_json, const char* topology_json, ms_router_t* opt_router) {
    return capi_try<ms_ctrl_t*>(nullptr, [&]() {
        const auto pol = ctrl::PolicyConfig::from_json(parse_json_obj(policy_json));
        const auto topo = (topology_json && topology_json[0])
                              ? ctrl::ClusterTopologyProfile::from_json(json::parse(topology_json))
                              : ctrl::ClusterTopologyProfile::a100_pcie_8gpu_default();
        return new ms_ctrl_handle{
            std::make_shared<ctrl::MorphControlEngine>(pol, topo, opt_router ? opt_router->ptr : nullptr)};
    });
}
void ms_ctrl_destroy(ms_ctrl_t* c) { delete c; }
char* ms_ctrl_op_json(ms_ctrl_t* c, const char* op, const char* req_json) {
    return capi_handle<ms_ctrl_t, char*>(c, "ms_ctrl_op_json: null handle", nullptr, [&](auto& eng) -> char* {
        if (!op || !op[0]) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_ctrl_op_json: null or empty op");
            return nullptr;
        }
        return dup_json_str(dispatch_ctrl_op(eng, std::string(op), parse_json_obj(req_json)));
    });
}

ms_gpu_queue_t* ms_gpu_queue_create(const char* policy_json) {
    return capi_try<ms_gpu_queue_t*>(nullptr, [&]() {
        return new ms_gpu_queue_handle{
            std::make_unique<ctrl::GpuWaitQueueScheduler>(ctrl::GpuQueuePolicy::from_json(parse_json_obj(policy_json)))};
    });
}
void ms_gpu_queue_destroy(ms_gpu_queue_t* q) { delete q; }
char* ms_gpu_queue_op_json(ms_gpu_queue_t* q, const char* op, const char* req_json) {
    return capi_handle<ms_gpu_queue_t, char*>(q, "ms_gpu_queue_op_json: null handle", nullptr, [&](auto& sched) -> char* {
        if (!op || !op[0]) {
            set_err_code_msg(MS_ERR_INVALID_ARG, "ms_gpu_queue_op_json: null or empty op");
            return nullptr;
        }
        return dup_json_str(dispatch_gpu_queue_op(sched, std::string(op), parse_json_obj(req_json)));
    });
}

}  // extern "C"
