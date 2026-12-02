#include "morphserve/control/morph_controller.hpp"

#include "morphserve/control/hash_util.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace morphserve::control {

namespace {

struct ArTpotFlags {
    bool p95_ok = true;
    bool mean_ok = true;
    bool strict_max_ok = true;
};

void update_tpot_flags(const std::vector<double>& vals, double tpot_cap, ArTpotFlags& f) {
    if (vals.empty()) return;
    if (percentile_raw(vals, 95.0) > tpot_cap) f.p95_ok = false;
    if (mean_raw(vals) > tpot_cap) f.mean_ok = false;
    if (std::any_of(vals.begin(), vals.end(), [&](double x) { return x > tpot_cap; })) f.strict_max_ok = false;
}

ArTpotFlags eval_ar_slos(
    const std::vector<double>& ar_ttfts_ms,
    const std::vector<double>& ar_tpots_ms,
    const std::vector<std::vector<double>>& ar_turn_tpots_ms,
    double default_ttft_cap,
    double tpot_cap,
    const std::vector<double>& per_turn_ttft_caps = {}) {
    for (size_t i = 0; i < ar_ttfts_ms.size(); ++i) {
        const double cap = (i < per_turn_ttft_caps.size() && per_turn_ttft_caps[i] > 0.0)
                               ? per_turn_ttft_caps[i]
                               : default_ttft_cap;
        if (ar_ttfts_ms[i] > cap) return ArTpotFlags{false, false, false};
    }
    ArTpotFlags flags{true, true, true};
    const bool has_buckets = std::any_of(
        ar_turn_tpots_ms.begin(), ar_turn_tpots_ms.end(), [](const auto& tv) { return !tv.empty(); });
    if (has_buckets) {
        for (const auto& tv : ar_turn_tpots_ms) update_tpot_flags(tv, tpot_cap, flags);
    } else {
        update_tpot_flags(ar_tpots_ms, tpot_cap, flags);
    }
    return flags;
}

bool select_ar_slo_by_mode(const ArTpotFlags& f, const std::string& mode) noexcept {
    if (mode == "turn_mean") return f.mean_ok;
    if (mode == "token_max" || mode == "strict_max") return f.strict_max_ok;
    return f.p95_ok;
}

template <typename T>
std::vector<T> parse_num_array(const nlohmann::json& j, const char* key) {
    std::vector<T> out;
    if (j.is_object() && j.contains(key) && j[key].is_array()) {
        out.reserve(j[key].size());
        for (const auto& v : j[key]) {
            if (v.is_number()) out.push_back(v.get<T>());
        }
    }
    return out;
}

std::vector<std::vector<double>> parse_nested_double_array(const nlohmann::json& j, const char* key) {
    std::vector<std::vector<double>> out;
    if (j.is_object() && j.contains(key) && j[key].is_array()) {
        out.reserve(j[key].size());
        for (const auto& row : j[key]) {
            if (!row.is_array()) continue;
            std::vector<double> tv;
            tv.reserve(row.size());
            for (const auto& v : row) if (v.is_number()) tv.push_back(v.get<double>());
            out.push_back(std::move(tv));
        }
    }
    return out;
}

std::vector<int> parse_bool_or_int_array(const nlohmann::json& j, const char* key) {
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

std::optional<double> first_number_opt(const nlohmann::json& j, std::initializer_list<const char*> keys) {
    if (!j.is_object()) return std::nullopt;
    for (const char* k : keys) {
        if (j.contains(k) && j[k].is_number()) return j[k].get<double>();
    }
    return std::nullopt;
}

std::optional<bool> opt_bool(const nlohmann::json& j, const char* key) {
    if (j.is_object() && j.contains(key) && j[key].is_boolean()) return j[key].get<bool>();
    return std::nullopt;
}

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

int default_dit_steps_for(const PolicyConfig& policy) noexcept {
    return (policy.model_family == "internvl_u") ? 16 : 20;
}

std::vector<double> build_explicit_ar_ttft_caps(
    const PolicyConfig& policy,
    size_t n_ttfts,
    const std::vector<int>& has_image,
    const std::vector<int>& num_images,
    const std::vector<int>& image_res,
    std::optional<double> k_ar_opt,
    double scale) {
    std::vector<double> caps;
    if (has_image.empty() && num_images.empty()) return caps;
    const size_t n = std::max({n_ttfts, has_image.size(), num_images.size()});
    caps.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        int n_img = (i < num_images.size()) ? std::max(0, num_images[i]) : 0;
        bool has_img = (i < has_image.size()) ? (has_image[i] != 0) : (n_img > 0);
        if (has_img && n_img <= 0) n_img = 1;
        if (n_img > 0) has_img = true;
        const int res = (i < image_res.size() && image_res[i] > 0) ? image_res[i] : 512;
        caps.push_back(policy.ar_ttft_slo_for(has_img, n_img, res, k_ar_opt) * scale);
    }
    return caps;
}

double resolve_turn_ar_ttft_cap_ms(
    const PolicyConfig& policy,
    const TurnRecordInput& tr,
    const std::string& session_quadrant,
    int prev_dit_height,
    std::optional<double> k_ar_opt,
    double slo_time_scale) {
    bool has_img = false;
    int n_img = 0;
    if (tr.has_image.has_value() || tr.num_images.has_value() || tr.use_prev_image) {
        if (tr.has_image.has_value()) has_img = *tr.has_image;
        if (tr.num_images.has_value()) {
            n_img = std::max(0, *tr.num_images);
            if (n_img > 0) has_img = true;
        }
        if (tr.use_prev_image) {
            has_img = true;
            n_img = std::max(1, n_img);
        }
        if (has_img && n_img <= 0) n_img = 1;
    } else if (session_quadrant == "multi_image_vqa") {
        has_img = true;
        n_img = 2;
    } else if (prev_dit_height > 0 || (tr.modality_plan == "ar_only" && tr.kv_mib.has_value() && *tr.kv_mib >= 100.0)) {
        has_img = true;
        n_img = 1;
    }
    const int res = (tr.image_res > 0) ? tr.image_res
                                       : ((tr.height > 0) ? tr.height : ((prev_dit_height > 0) ? prev_dit_height : 512));
    return policy.ar_ttft_slo_for(has_img, n_img, res, k_ar_opt) * slo_time_scale;
}

std::vector<double> build_session_ar_ttft_caps(
    const PolicyConfig& policy,
    const SessionOutcomeInput& out,
    std::optional<double> k_ar_opt,
    double slo_time_scale) {
    auto caps = build_explicit_ar_ttft_caps(
        policy, out.ar_ttfts_ms.size(), out.ar_turn_has_image, out.ar_turn_num_images, out.ar_turn_image_res,
        k_ar_opt, slo_time_scale);
    if (!caps.empty()) return caps;
    if (!out.turn_records.empty()) {
        int prev_dit_height = 0;
        for (const auto& tr : out.turn_records) {
            if (tr.modality_plan == "ar_only" || tr.modality_plan == "cot_then_dit" || tr.ar_ttft_ms.has_value()) {
                caps.push_back(resolve_turn_ar_ttft_cap_ms(policy, tr, out.quadrant, prev_dit_height, k_ar_opt, slo_time_scale));
            }
            if (tr.modality_plan == "dit_t2i" || tr.modality_plan == "dit_edit" ||
                tr.modality_plan == "cot_then_dit" || tr.dit_ms.has_value()) {
                prev_dit_height = (tr.height > 0) ? tr.height : 512;
            }
        }
        return caps;
    }
    if (!out.quadrant.empty() && !out.ar_ttfts_ms.empty()) {
        caps.reserve(out.ar_ttfts_ms.size());
        const bool is_vqa = (out.quadrant == "multi_image_vqa");
        const bool is_interleaved = (out.quadrant == "interleaved_co_creation");
        const int res = (!out.dit_turn_heights.empty() && out.dit_turn_heights[0] > 0) ? out.dit_turn_heights[0] : 512;
        for (size_t i = 0; i < out.ar_ttfts_ms.size(); ++i) {
            const bool has_img = is_vqa || (is_interleaved && i > 0);
            const int n_img = is_vqa ? 2 : (has_img ? 1 : 0);
            caps.push_back(policy.ar_ttft_slo_for(has_img, n_img, res, k_ar_opt) * slo_time_scale);
        }
    }
    return caps;
}

bool evaluate_dit_turns_ok(
    const PolicyConfig& policy,
    const std::vector<double>& dit_turns_ms,
    const std::vector<int>& dit_heights,
    const std::vector<int>& dit_steps,
    std::optional<double> k_dit_opt,
    double slo_time_scale) {
    for (size_t i = 0; i < dit_turns_ms.size(); ++i) {
        const int h = (i < dit_heights.size() && dit_heights[i] > 0) ? dit_heights[i] : 512;
        const int st = (i < dit_steps.size() && dit_steps[i] > 0) ? dit_steps[i] : default_dit_steps_for(policy);
        if (dit_turns_ms[i] > policy.dit_turn_slo_for(h, st, k_dit_opt) * slo_time_scale) return false;
    }
    return true;
}

bool evaluate_outcome_at_k(
    const PolicyConfig& policy,
    const SessionOutcomeInput& out,
    double k_ar,
    double k_dit,
    double slo_time_scale,
    double ar_tpot_time_scale = -1.0) {
    if (out.status != "ok") return false;
    const double tpot_scale = (ar_tpot_time_scale > 0.0) ? ar_tpot_time_scale : slo_time_scale;
    const std::string fam = (policy.model_family == "internvl_u") ? "internvl_u" : "bagel";
    const auto slo = default_operator_profile().slo_thresholds_ms(k_ar, fam);
    const auto per_turn_caps = build_session_ar_ttft_caps(policy, out, k_ar, slo_time_scale);
    const ArTpotFlags ar_flags = eval_ar_slos(
        out.ar_ttfts_ms, out.ar_tpots_ms, out.ar_turn_tpots_ms,
        slo.at("ar_ttft_slo_ms") * slo_time_scale, slo.at("ar_tpot_slo_ms") * tpot_scale, per_turn_caps);
    if (!select_ar_slo_by_mode(ar_flags, policy.ar_tpot_slo_mode)) return false;
    return evaluate_dit_turns_ok(policy, out.dit_turns_ms, out.dit_turn_heights, out.dit_turn_steps, k_dit, slo_time_scale);
}

struct TurnSloEval {
    bool is_ok = false;
    bool has_ar = false;
    bool has_dit = false;
    bool ar_ok = true;
    bool dit_ok = true;
    bool joint_ok = false;
};

TurnSloEval evaluate_turn_record_slo(
    const PolicyConfig& policy,
    const TurnRecordInput& tr,
    double ar_ttft_cap,
    double ar_tpot_cap,
    std::optional<double> k_dit_opt,
    double slo_time_scale) {
    TurnSloEval ev;
    ev.has_ar = (tr.modality_plan == "ar_only" || tr.modality_plan == "cot_then_dit" || tr.ar_ttft_ms.has_value());
    ev.has_dit = (tr.modality_plan == "dit_t2i" || tr.modality_plan == "dit_edit" ||
                  tr.modality_plan == "cot_then_dit" || tr.dit_ms.has_value());
    if (tr.status != "ok") {
        ev.ar_ok = ev.dit_ok = false;
        return ev;
    }
    ev.is_ok = true;
    if (ev.has_ar) {
        const bool is_mean = (policy.ar_tpot_slo_mode == "turn_mean");
        const bool is_max = (policy.ar_tpot_slo_mode == "token_max" || policy.ar_tpot_slo_mode == "strict_max");
        bool tpot_ok = true;
        if (!tr.ar_tpots_ms.empty()) {
            if (is_mean) tpot_ok = mean_raw(tr.ar_tpots_ms) <= ar_tpot_cap;
            else if (is_max) tpot_ok = *std::max_element(tr.ar_tpots_ms.begin(), tr.ar_tpots_ms.end()) <= ar_tpot_cap;
            else tpot_ok = percentile_raw(tr.ar_tpots_ms, 95.0) <= ar_tpot_cap;
        } else if (is_mean && tr.ar_tpot_mean_ms.has_value()) {
            tpot_ok = *tr.ar_tpot_mean_ms <= ar_tpot_cap;
        } else if (is_max && tr.ar_tpot_strict_max_ms.has_value()) {
            tpot_ok = *tr.ar_tpot_strict_max_ms <= ar_tpot_cap;
        } else if (tr.ar_tpot_p95_ms.has_value()) {
            tpot_ok = *tr.ar_tpot_p95_ms <= ar_tpot_cap;
        }
        ev.ar_ok = (tr.ar_ttft_ms.value_or(0.0) <= ar_ttft_cap) && tpot_ok;
    }
    if (ev.has_dit) {
        const int h = (tr.height > 0) ? tr.height : 512;
        const int st = (tr.dit_steps > 0) ? tr.dit_steps : default_dit_steps_for(policy);
        ev.dit_ok = (tr.dit_ms.value_or(0.0) <= policy.dit_turn_slo_for(h, st, k_dit_opt) * slo_time_scale);
    }
    ev.joint_ok = (!ev.has_ar || ev.ar_ok) && (!ev.has_dit || ev.dit_ok);
    return ev;
}

struct SessionTurnCounts {
    size_t planned_turns = 0;
    size_t completed_turns = 0;
    size_t joint_ok_turns = 0;
    size_t planned_ar_turns = 0;
    size_t ar_ok_turns = 0;
    size_t planned_dit_turns = 0;
    size_t dit_ok_turns = 0;
};

SessionTurnCounts evaluate_session_turn_counts(
    const PolicyConfig& policy,
    const SessionOutcomeInput& out,
    std::optional<double> k_ar_opt,
    double ar_tpot_cap,
    std::optional<double> k_dit_opt,
    double slo_time_scale,
    bool fallback_joint_ok,
    bool fallback_ar_ok,
    bool fallback_dit_ok) {
    SessionTurnCounts c;
    const size_t n_rec = out.turn_records.size();
    const size_t raw_planned = (out.planned_turns > 0) ? static_cast<size_t>(out.planned_turns) : 0;
    if (n_rec == 0) {
        c.planned_turns = std::max<size_t>(1, raw_planned);
        const bool is_ok = (out.status == "ok");
        c.completed_turns = is_ok ? c.planned_turns : 0;
        c.joint_ok_turns = (is_ok && fallback_joint_ok) ? c.planned_turns : 0;
        c.planned_ar_turns = (out.planned_ar_turns >= 0) ? static_cast<size_t>(out.planned_ar_turns) : out.ar_ttfts_ms.size();
        c.planned_dit_turns = (out.planned_dit_turns >= 0) ? static_cast<size_t>(out.planned_dit_turns) : out.dit_turns_ms.size();
        c.ar_ok_turns = (is_ok && fallback_ar_ok) ? c.planned_ar_turns : 0;
        c.dit_ok_turns = (is_ok && fallback_dit_ok) ? c.planned_dit_turns : 0;
        return c;
    }

    size_t seen_ar = 0, seen_dit = 0;
    int prev_dit_height = 0;
    for (const auto& tr : out.turn_records) {
        const double cap = resolve_turn_ar_ttft_cap_ms(policy, tr, out.quadrant, prev_dit_height, k_ar_opt, slo_time_scale);
        const TurnSloEval ev = evaluate_turn_record_slo(policy, tr, cap, ar_tpot_cap, k_dit_opt, slo_time_scale);
        if (ev.is_ok) ++c.completed_turns;
        if (ev.joint_ok) ++c.joint_ok_turns;
        if (ev.has_ar) {
            ++seen_ar;
            if (ev.ar_ok) ++c.ar_ok_turns;
        }
        if (ev.has_dit) {
            ++seen_dit;
            if (ev.dit_ok) ++c.dit_ok_turns;
            prev_dit_height = (tr.height > 0) ? tr.height : 512;
        }
    }
    c.planned_turns = std::max(n_rec, raw_planned);
    c.planned_ar_turns = std::max(seen_ar, (out.planned_ar_turns >= 0) ? static_cast<size_t>(out.planned_ar_turns) : seen_ar);
    c.planned_dit_turns = std::max(seen_dit, (out.planned_dit_turns >= 0) ? static_cast<size_t>(out.planned_dit_turns) : seen_dit);
    return c;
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

nlohmann::json failure_aware_quantile(const std::vector<double>& survivors, size_t total_units, double q_pct) {
    if (total_units == 0 || survivors.empty()) return nullptr;
    const double surv_frac = static_cast<double>(survivors.size()) / static_cast<double>(total_units);
    const double q_frac = q_pct / 100.0;
    if (q_frac > surv_frac + 1e-9) return nullptr;
    return percentile_rounded(survivors, std::min(100.0, (q_frac / std::max(1e-9, surv_frac)) * 100.0));
}

nlohmann::json build_improper_cdf_points(const std::vector<double>& survivors, size_t total_units) {
    nlohmann::json pts = nlohmann::json::array();
    for (double q : {5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 85.0, 90.0, 95.0, 99.0}) {
        pts.push_back({{"p", q}, {"ms", failure_aware_quantile(survivors, total_units, q)}});
    }
    return pts;
}

void put_dist_stats(nlohmann::json& dst, const std::string& prefix, const std::vector<double>& vals) {
    dst[prefix + "_mean_ms"] = round_2(mean_raw(vals));
    dst[prefix + "_p50_ms"] = percentile_rounded(vals, 50.0);
    dst[prefix + "_p95_ms"] = percentile_rounded(vals, 95.0);
    dst[prefix + "_p99_ms"] = percentile_rounded(vals, 99.0);
}

void put_failure_quantiles(
    nlohmann::json& dst,
    const std::string& prefix,
    const std::vector<double>& vals,
    size_t total_units) {
    dst[prefix + "_p50_ms"] = failure_aware_quantile(vals, total_units, 50.0);
    dst[prefix + "_p90_ms"] = failure_aware_quantile(vals, total_units, 90.0);
    dst[prefix + "_p95_ms"] = failure_aware_quantile(vals, total_units, 95.0);
    dst[prefix + "_p99_ms"] = failure_aware_quantile(vals, total_units, 99.0);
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

TurnRecordInput TurnRecordInput::from_json(const nlohmann::json& j, int default_turn_idx) {
    TurnRecordInput tr;
    tr.turn_idx = default_turn_idx;
    if (!j.is_object()) return tr;
    tr.turn_idx = j.value("turn_idx", default_turn_idx);
    tr.modality_plan = j.value("modality_plan", "");
    tr.status = j.value("status", "ok");
    tr.ar_ttft_ms = first_number_opt(j, {"ar_ttft_ms", "ttft_ms"});
    tr.ar_tpots_ms = parse_num_array<double>(j, "ar_tpots_ms");
    tr.ar_tpot_p95_ms = first_number_opt(j, {"ar_tpot_p95_ms", "ar_tpot_ms"});
    tr.ar_tpot_mean_ms = first_number_opt(j, {"ar_tpot_mean_ms"});
    tr.ar_tpot_strict_max_ms = first_number_opt(j, {"ar_tpot_strict_max_ms"});
    tr.dit_ms = first_number_opt(j, {"dit_ms", "dit_turn_ms", "dit_lat_ms"});
    tr.height = static_cast<int>(first_number_opt(j, {"height"}).value_or(0.0));
    tr.dit_steps = static_cast<int>(first_number_opt(j, {"dit_steps"}).value_or(0.0));
    if (auto km = first_number_opt(j, {"kv_mib"}); km.has_value()) tr.kv_mib = *km;
    else if (auto kb = first_number_opt(j, {"kv_bytes"}); kb.has_value()) tr.kv_mib = *kb / static_cast<double>(kMiB);
    tr.has_image = opt_bool(j, "has_image");
    if (j.contains("num_images") && j["num_images"].is_number()) tr.num_images = j["num_images"].get<int>();
    else if (j.contains("image_paths") && j["image_paths"].is_array()) tr.num_images = static_cast<int>(j["image_paths"].size());
    tr.image_res = static_cast<int>(first_number_opt(j, {"image_res"}).value_or(0.0));
    tr.use_prev_image = opt_bool(j, "use_prev_image").value_or(false);
    tr.queue_ms = first_number_opt(j, {"queue_ms", "queue_wait_ms"});
    tr.h2d_weight_ms = first_number_opt(j, {"h2d_weight_ms", "h2d_ms", "morph_h2d_ms"});
    tr.kv_transfer_ms = first_number_opt(j, {"kv_transfer_ms", "kv_ship_ms", "state_ship_ms"});
    tr.vae_ms = first_number_opt(j, {"vae_ms", "vae_decode_ms"});
    tr.preempt_yield_ms = first_number_opt(j, {"preempt_yield_ms", "yield_ms"});
    return tr;
}

SessionOutcomeInput SessionOutcomeInput::from_json(const nlohmann::json& j) {
    SessionOutcomeInput o;
    if (!j.is_object()) return o;
    o.status = j.value("status", "error");
    if (j.contains("quadrant") && j["quadrant"].is_string()) o.quadrant = j["quadrant"].get<std::string>();
    if (j.contains("phase_label") && j["phase_label"].is_string()) o.phase_label = j["phase_label"].get<std::string>();
    o.arrival_offset_s = first_number_opt(j, {"arrival_offset_s"}).value_or(0.0);
    o.e2e_ms = first_number_opt(j, {"e2e_ms"});
    if (auto aj = first_number_opt(j, {"active_jct_ms"}); aj.has_value()) o.active_jct_ms = std::max(0.0, *aj);
    o.think_time_ms = first_number_opt(j, {"think_time_ms"}).value_or(0.0);
    if (j.contains("planned_turns") && j["planned_turns"].is_number()) o.planned_turns = j["planned_turns"].get<int>();
    if (j.contains("planned_ar_turns") && j["planned_ar_turns"].is_number()) o.planned_ar_turns = j["planned_ar_turns"].get<int>();
    if (j.contains("planned_dit_turns") && j["planned_dit_turns"].is_number()) o.planned_dit_turns = j["planned_dit_turns"].get<int>();
    o.ar_ttfts_ms = parse_num_array<double>(j, "ar_ttfts_ms");
    o.ar_tpots_ms = parse_num_array<double>(j, "ar_tpots_ms");
    o.ar_turn_tpots_ms = parse_nested_double_array(j, "ar_turn_tpots_ms");
    o.ar_turn_has_image = parse_bool_or_int_array(j, "ar_turn_has_image");
    o.ar_turn_num_images = parse_num_array<int>(j, "ar_turn_num_images");
    o.ar_turn_image_res = parse_num_array<int>(j, "ar_turn_image_res");
    o.dit_turns_ms = parse_num_array<double>(j, "dit_turns_ms");
    o.dit_turn_heights = parse_num_array<int>(j, "dit_turn_heights");
    o.dit_turn_steps = parse_num_array<int>(j, "dit_turn_steps");
    o.ar_slo_met = opt_bool(j, "ar_slo_met");
    o.ar_slo_mean_tpot_met = opt_bool(j, "ar_slo_mean_tpot_met");
    o.ar_slo_strict_max_tpot_met = opt_bool(j, "ar_slo_strict_max_tpot_met");
    o.dit_slo_met = opt_bool(j, "dit_slo_met");
    o.joint_slo_met = opt_bool(j, "joint_slo_met");
    o.resident_alpha_sample = first_number_opt(j, {"resident_alpha_sample"});
    o.queue_ms = first_number_opt(j, {"queue_ms", "queue_wait_ms"});
    o.h2d_weight_ms = first_number_opt(j, {"h2d_weight_ms", "h2d_ms", "morph_h2d_ms"});
    o.kv_transfer_ms = first_number_opt(j, {"kv_transfer_ms", "kv_ship_ms", "state_ship_ms"});
    o.vae_ms = first_number_opt(j, {"vae_ms", "vae_decode_ms"});
    o.preempt_yield_ms = first_number_opt(j, {"preempt_yield_ms", "yield_ms"});
    o.path_a_ships = j.value("path_a_ships", 0);
    if (j.contains("path_b_weight_morphs") && j["path_b_weight_morphs"].is_number()) {
        o.path_b_morphs = o.path_b_weight_morphs = j["path_b_weight_morphs"].get<int>();
    } else {
        o.path_b_morphs = o.path_b_weight_morphs = j.value("path_b_morphs", 0);
    }
    o.path_b_local_hot = j.value("path_b_local_hot", 0);
    o.preempted_ar_turns = j.value("preempted_ar_turns", 0);
    o.total_yields = j.value("total_yields", 0);
    o.oom_retries = j.value("oom_retries", 0);
    o.cross_node_ships = j.value("cross_node_ships", 0);
    if (j.contains("cross_node_ship_bytes_list") && j["cross_node_ship_bytes_list"].is_array()) {
        for (const auto& b : j["cross_node_ship_bytes_list"]) {
            if (b.is_number()) o.max_cross_node_ship_bytes = std::max(o.max_cross_node_ship_bytes, b.get<int64_t>());
        }
    }
    if (j.contains("turn_records") && j["turn_records"].is_array()) {
        o.turn_records.reserve(j["turn_records"].size());
        for (size_t pos = 0; pos < j["turn_records"].size(); ++pos) {
            if (j["turn_records"][pos].is_object()) {
                o.turn_records.push_back(TurnRecordInput::from_json(j["turn_records"][pos], static_cast<int>(pos)));
            }
        }
    }
    return o;
}

WorkerStatsInput WorkerStatsInput::from_json(const nlohmann::json& st) {
    WorkerStatsInput w;
    if (!st.is_object()) return w;
    const double nvml_pk = first_number_opt(st, {"nvml_peak_used_mib"}).value_or(0.0);
    const double comb = (nvml_pk > 0.0) ? nvml_pk : first_number_opt(st, {"combined_physical_mib", "peak_reserved_mib"}).value_or(0.0);
    w.nvml_peak_used_mib = (nvml_pk > 0.0) ? nvml_pk : comb;
    w.combined_physical_mib = comb;
    w.pytorch_reserved_mib = first_number_opt(st, {"pytorch_reserved_mib", "peak_reserved_mib"}).value_or(0.0);
    w.nvml_sm_util_mean_pct = first_number_opt(st, {"nvml_sm_util_mean_pct", "sm_util_mean_pct"});
    w.nvml_mem_util_mean_pct = first_number_opt(st, {"nvml_mem_util_mean_pct", "mem_util_mean_pct"});
    w.effective_hbm_util_mean_pct = first_number_opt(st, {"effective_hbm_util_mean_pct", "hbm_util_mean_pct"});

    const bool has_vs = st.contains("vmm_stats") && st["vmm_stats"].is_object();
    if (auto vp = first_number_opt(st, {"vmm_physical_pool_mib"}); vp.has_value()) {
        w.vmm_physical_pool_mib = *vp;
    } else if (has_vs) {
        w.vmm_physical_pool_mib = first_number_opt(st["vmm_stats"], {"pool_total_bytes"}).value_or(0.0) / static_cast<double>(kMiB);
    }
    w.oom_count = st.value("oom_count", 0);
    w.kv_host_swap_outs = (st.contains("kv_host_swap_outs") && st["kv_host_swap_outs"].is_number())
                              ? st["kv_host_swap_outs"].get<int>()
                              : (has_vs ? st["vmm_stats"].value("kv_swap_outs_total", 0) : 0);
    w.kv_host_swap_ins = (st.contains("kv_host_swap_ins") && st["kv_host_swap_ins"].is_number())
                             ? st["kv_host_swap_ins"].get<int>()
                             : (has_vs ? st["vmm_stats"].value("kv_swap_ins_total", 0) : 0);
    w.kv_host_swap_sessions = st.value("kv_host_swap_sessions", 0);
    w.kv_host_swap_regions = st.value("kv_host_swap_regions", 0);
    w.kv_swap_in_sessions_total =
        (st.contains("kv_swap_in_sessions_total") && st["kv_swap_in_sessions_total"].is_number())
            ? st["kv_swap_in_sessions_total"].get<int64_t>()
            : (has_vs ? st["vmm_stats"].value("kv_swap_in_sessions_total", int64_t{0}) : int64_t{0});
    w.kv_swap_in_us_total =
        (st.contains("kv_swap_in_us_total") && st["kv_swap_in_us_total"].is_number())
            ? st["kv_swap_in_us_total"].get<double>()
            : (has_vs ? st["vmm_stats"].value("kv_swap_in_us_total", 0.0) : 0.0);
    w.kv_swap_in_p95_us =
        (st.contains("kv_swap_in_p95_us") && st["kv_swap_in_p95_us"].is_number())
            ? st["kv_swap_in_p95_us"].get<double>()
            : (has_vs ? st["vmm_stats"].value("kv_swap_in_p95_us", 0.0) : 0.0);
    w.kv_swap_in_mean_ms = st.value("kv_swap_in_mean_ms", 0.0);
    w.kv_swap_in_p95_ms = st.value("kv_swap_in_p95_ms", 0.0);
    w.kv_recompute_evictions = st.value("kv_recompute_evictions", 0);
    w.kv_recompute_restores = st.value("kv_recompute_restores", 0);
    w.kv_recompute_total_ms = st.value("kv_recompute_total_ms", 0.0);
    if (has_vs) {
        const auto& vs = st["vmm_stats"];
        w.overflow_creates = vs.value("overflow_creates", 0);
        w.super_to_fine_carves = vs.value("super_to_fine_carves", 0);
        w.expert_auto_evictions_for_kv = vs.value("expert_auto_evictions_for_kv", 0);
        w.expert_auto_evictions_for_transient = vs.value("expert_auto_evictions_for_transient", 0);
    }
    return w;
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
    const double scale = (slo_time_scale > 0.0) ? slo_time_scale : 1.0;
    const double tpot_scale = (ar_tpot_time_scale > 0.0) ? ar_tpot_time_scale : scale;
    const auto per_turn_caps = build_explicit_ar_ttft_caps(
        policy, ar_ttfts_ms.size(), ar_turn_has_image, ar_turn_num_images, ar_turn_image_res, std::nullopt, scale);
    const ArTpotFlags ar_flags = eval_ar_slos(
        ar_ttfts_ms, ar_tpots_ms, ar_turn_tpots_ms,
        policy.ar_ttft_slo_ms * scale, policy.ar_tpot_slo_ms * tpot_scale, per_turn_caps);
    const bool ar_ok = select_ar_slo_by_mode(ar_flags, policy.ar_tpot_slo_mode);
    const bool dit_ok = evaluate_dit_turns_ok(policy, dit_turns_ms, dit_heights, dit_steps, std::nullopt, scale);
    return {
        {"ar_slo_met", ar_ok},
        {"ar_slo_p95_tpot_met", ar_flags.p95_ok},
        {"ar_slo_mean_tpot_met", ar_flags.mean_ok},
        {"ar_slo_strict_max_tpot_met", ar_flags.strict_max_ok},
        {"dit_slo_met", dit_ok},
        {"joint_slo_met", ar_ok && dit_ok},
    };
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
    const double scale = (slo_time_scale > 0.0) ? slo_time_scale : 1.0;
    const double tpot_scale = (ar_tpot_time_scale > 0.0) ? ar_tpot_time_scale : scale;
    const double eff_ar_ttft_slo_ms = policy.ar_ttft_slo_ms * scale;
    const double eff_ar_tpot_slo_ms = policy.ar_tpot_slo_ms * tpot_scale;

    double peak_res_mib = 0.0, peak_nvml_mib = 0.0, peak_pytorch_res_mib = 0.0, max_vmm_pool_mib = 0.0;
    int worker_ooms = 0, kv_host_swap_outs = 0, kv_host_swap_ins = 0;
    int kv_host_swap_sessions = 0, kv_host_swap_regions = 0;
    int64_t kv_swap_in_sessions_total = 0, kv_swap_in_fallback_weight = 0;
    double kv_swap_in_us_total = 0.0, kv_swap_in_p95_ms_max = 0.0, kv_swap_in_fallback_ms_weighted = 0.0;
    int kv_recompute_evictions = 0, kv_recompute_restores = 0;
    double kv_recompute_total_ms = 0.0;
    int overflow_creates = 0, carves = 0, evict_kv = 0, evict_tr = 0;
    std::vector<double> sm_util_samples, mem_util_samples, eff_hbm_util_samples;
    std::vector<std::pair<double, double>> realtime_alpha_samples;

    auto collect_meta = [&](const nlohmann::json& obj) {
        if (!obj.is_object()) return;
        if (obj.contains("alpha_timeline") && obj["alpha_timeline"].is_array()) {
            for (const auto& s : obj["alpha_timeline"]) {
                auto t = first_number_opt(s, {"t_s", "time_s", "offset_s"});
                auto a = first_number_opt(s, {"mean_alpha", "alpha", "resident_alpha"});
                if (t && a) realtime_alpha_samples.emplace_back(*t, *a);
            }
        }
        if (auto v = first_number_opt(obj, {"nvml_sm_util_mean_pct", "sm_util_mean_pct"})) sm_util_samples.push_back(*v);
        if (auto v = first_number_opt(obj, {"nvml_mem_util_mean_pct", "mem_util_mean_pct"})) mem_util_samples.push_back(*v);
        if (auto v = first_number_opt(obj, {"effective_hbm_util_mean_pct", "hbm_util_mean_pct"})) eff_hbm_util_samples.push_back(*v);
    };

    auto ingest_worker = [&](const nlohmann::json& raw_st) {
        if (!raw_st.is_object()) return;
        const WorkerStatsInput ws = WorkerStatsInput::from_json(raw_st);
        peak_res_mib = std::max(peak_res_mib, ws.combined_physical_mib);
        peak_nvml_mib = std::max(peak_nvml_mib, ws.nvml_peak_used_mib);
        peak_pytorch_res_mib = std::max(peak_pytorch_res_mib, ws.pytorch_reserved_mib);
        max_vmm_pool_mib = std::max(max_vmm_pool_mib, ws.vmm_physical_pool_mib);
        collect_meta(raw_st);
        worker_ooms += ws.oom_count;
        kv_host_swap_outs += ws.kv_host_swap_outs;
        kv_host_swap_ins += ws.kv_host_swap_ins;
        kv_host_swap_sessions += ws.kv_host_swap_sessions;
        kv_host_swap_regions += ws.kv_host_swap_regions;
        kv_swap_in_sessions_total += ws.kv_swap_in_sessions_total;
        kv_swap_in_us_total += ws.kv_swap_in_us_total;
        const double w_p95_ms =
            (ws.kv_swap_in_p95_ms > 0.0) ? ws.kv_swap_in_p95_ms : (ws.kv_swap_in_p95_us / 1000.0);
        if (w_p95_ms > kv_swap_in_p95_ms_max) kv_swap_in_p95_ms_max = w_p95_ms;
        if (ws.kv_swap_in_sessions_total <= 0 && ws.kv_swap_in_mean_ms > 0.0) {
            const int64_t wt = std::max<int64_t>(1, ws.kv_host_swap_ins);
            kv_swap_in_fallback_ms_weighted += ws.kv_swap_in_mean_ms * static_cast<double>(wt);
            kv_swap_in_fallback_weight += wt;
        }
        kv_recompute_evictions += ws.kv_recompute_evictions;
        kv_recompute_restores += ws.kv_recompute_restores;
        kv_recompute_total_ms += ws.kv_recompute_total_ms;
        overflow_creates += ws.overflow_creates;
        carves += ws.super_to_fine_carves;
        evict_kv += ws.expert_auto_evictions_for_kv;
        evict_tr += ws.expert_auto_evictions_for_transient;
    };

    if (worker_stats_array.is_array()) {
        for (const auto& raw_st : worker_stats_array) ingest_worker(raw_st);
    } else if (worker_stats_array.is_object()) {
        if (worker_stats_array.contains("workers") && worker_stats_array["workers"].is_array()) {
            collect_meta(worker_stats_array);
            for (const auto& raw_st : worker_stats_array["workers"]) ingest_worker(raw_st);
        } else {
            ingest_worker(worker_stats_array);
        }
    }
    collect_meta(sim_extra_fields);

    const size_t n_outcomes = outcomes_array.is_array() ? outcomes_array.size() : 0;
    const size_t n_tot = std::max<size_t>(1, n_outcomes);
    std::vector<SessionOutcomeInput> parsed_outcomes;
    parsed_outcomes.reserve(n_outcomes);
    double min_arrival = 0.0, max_arrival = 0.0;
    for (size_t i = 0; i < n_outcomes; ++i) {
        SessionOutcomeInput o = SessionOutcomeInput::from_json(outcomes_array[i]);
        min_arrival = (i == 0) ? o.arrival_offset_s : std::min(min_arrival, o.arrival_offset_s);
        max_arrival = (i == 0) ? o.arrival_offset_s : std::max(max_arrival, o.arrival_offset_s);
        parsed_outcomes.push_back(std::move(o));
    }

    std::vector<size_t> core_indices;
    std::string eff_window_mode = "session_trim";
    double win_start_s = 0.0, win_end_s = 0.0;
    const double ws_s = std::max(0.0, policy.warmup_window_s);
    const double cd_s = std::max(0.0, policy.cooldown_s);
    if (n_outcomes > 0 && policy.steady_window_mode == "time" && max_arrival >= ws_s + cd_s + 10.0) {
        const double max_end_s = max_arrival - cd_s;
        const double we_s = (policy.steady_window_s > 0.0) ? std::min(ws_s + policy.steady_window_s, max_end_s) : max_end_s;
        if (we_s > ws_s + 1e-6) {
            for (size_t i = 0; i < n_outcomes; ++i) {
                if (parsed_outcomes[i].arrival_offset_s >= ws_s - 1e-9 &&
                    parsed_outcomes[i].arrival_offset_s <= we_s + 1e-9) {
                    core_indices.push_back(i);
                }
            }
            if (!core_indices.empty()) {
                eff_window_mode = "time";
                win_start_s = ws_s;
                win_end_s = we_s;
            }
        }
    }
    if (core_indices.empty() && n_outcomes > 0) {
        const size_t trim = (n_outcomes >= 20) ? static_cast<size_t>(static_cast<double>(n_outcomes) * policy.steady_state_trim_frac) : 0;
        const size_t cb = (trim > 0 && trim * 2 < n_outcomes) ? trim : 0;
        const size_t ce = (trim > 0 && trim * 2 < n_outcomes) ? (n_outcomes - trim) : n_outcomes;
        core_indices.reserve(ce - cb);
        for (size_t i = cb; i < ce; ++i) core_indices.push_back(i);
        win_start_s = win_end_s = parsed_outcomes[core_indices.front()].arrival_offset_s;
        for (size_t idx : core_indices) {
            win_start_s = std::min(win_start_s, parsed_outcomes[idx].arrival_offset_s);
            win_end_s = std::max(win_end_s, parsed_outcomes[idx].arrival_offset_s);
        }
    }

    std::vector<uint8_t> in_core(n_outcomes, 0);
    for (size_t idx : core_indices) in_core[idx] = 1;
    const size_t steady_sessions_cnt = core_indices.size();
    const size_t n_core = std::max<size_t>(1, steady_sessions_cnt);

    const double wall_s = std::max(1e-6, wall_seconds);
    double eff_steady_s = wall_s;
    if (eff_window_mode == "time" && (win_end_s - win_start_s) > 1e-6) {
        eff_steady_s = win_end_s - win_start_s;
    } else if (steady_sessions_cnt >= 2 && (win_end_s - win_start_s) > 1e-9) {
        eff_steady_s = (win_end_s - win_start_s) * static_cast<double>(steady_sessions_cnt) / static_cast<double>(steady_sessions_cnt - 1);
    }
    eff_steady_s = std::max(1e-6, eff_steady_s);

    double eff_full_s = wall_s;
    if (n_outcomes >= 2 && (max_arrival - min_arrival) > 1e-9) {
        eff_full_s = (max_arrival - min_arrival) * static_cast<double>(n_outcomes) / static_cast<double>(n_outcomes - 1);
    }
    eff_full_s = std::max(1e-6, eff_full_s);

    const double actual_arrival_qps = (n_outcomes == 0) ? 0.0 : (static_cast<double>(n_outcomes) / eff_full_s);
    const double actual_steady_arrival_qps = (steady_sessions_cnt == 0) ? 0.0 : (static_cast<double>(steady_sessions_cnt) / eff_steady_s);

    size_t ok_cnt = 0, oom_cnt = 0, err_cnt = 0, joint_cnt = 0;
    size_t total_planned_turns = 0, total_completed_turns = 0, total_turn_joint_ok = 0;
    int path_a_ships = 0, path_b_morphs = 0, path_b_weight_morphs = 0, path_b_local_hot = 0;
    int preempted_ar = 0, total_yields = 0, oom_retries = 0, cross_node_ships = 0;
    int64_t max_xnode_bytes = 0;

    size_t core_ok_cnt = 0, core_oom_cnt = 0, core_err_cnt = 0, core_joint_cnt = 0;
    size_t core_sessions_with_ar = 0, core_sessions_with_dit = 0;
    size_t core_ar_cnt = 0, core_ar_mean_cnt = 0, core_ar_strict_max_cnt = 0, core_dit_cnt = 0;
    size_t core_planned_turns = 0, core_completed_turns = 0, core_turn_joint_ok = 0;
    size_t core_planned_ar_turns = 0, core_turn_ar_ok = 0, core_planned_dit_turns = 0, core_turn_dit_ok = 0;

    std::vector<double> core_ok_e2es, core_ok_active_jcts, core_ok_ttfts, core_ok_tpots, core_ok_dits;
    std::vector<double> bd_queue_ms, bd_h2d_weight_ms, bd_kv_transfer_ms, bd_vae_ms, bd_preempt_yield_ms;

    struct TurnAcc {
        int total = 0, ok = 0, oom = 0, unreached = 0, slo_met = 0;
        std::vector<double> ttfts, tpots, dits, kv_mibs;
    };
    std::map<int, TurnAcc> turn_accs;

    struct BucketAcc {
        int sessions = 0, ok = 0, oom = 0, slo_met = 0, alpha_cnt = 0;
        double alpha_sum = 0.0;
        int path_a_ships = 0, path_b_morphs = 0, path_b_weight_morphs = 0, path_b_local_hot = 0, yields = 0;
        std::map<std::string, int> phase_counts;
        std::vector<double> ttfts, dits;
    };
    std::map<int, BucketAcc> ts_buckets;
    const bool has_realtime_alpha = !realtime_alpha_samples.empty();
    for (const auto& [t_s, a_val] : realtime_alpha_samples) {
        auto& ba = ts_buckets[static_cast<int>(std::floor(std::max(0.0, t_s) / 10.0))];
        ba.alpha_sum += a_val;
        ++ba.alpha_cnt;
    }

    auto push_breakdown = [&](const auto& src) -> bool {
        if (!src.queue_ms && !src.h2d_weight_ms && !src.kv_transfer_ms && !src.vae_ms && !src.preempt_yield_ms) return false;
        if (src.queue_ms) bd_queue_ms.push_back(std::max(0.0, *src.queue_ms));
        if (src.h2d_weight_ms) bd_h2d_weight_ms.push_back(std::max(0.0, *src.h2d_weight_ms));
        if (src.kv_transfer_ms) bd_kv_transfer_ms.push_back(std::max(0.0, *src.kv_transfer_ms));
        if (src.vae_ms) bd_vae_ms.push_back(std::max(0.0, *src.vae_ms));
        if (src.preempt_yield_ms) bd_preempt_yield_ms.push_back(std::max(0.0, *src.preempt_yield_ms));
        return true;
    };

    for (size_t i = 0; i < n_outcomes; ++i) {
        const auto& o = parsed_outcomes[i];
        const bool is_ok = (o.status == "ok");
        const bool is_oom = (o.status == "oom");
        const bool core = (in_core[i] != 0);
        bool ar_primary_ok = false, ar_mean_ok = false, ar_strict_max_ok = false, dit_ok = false, joint_ok = false;

        if (is_ok) {
            const auto per_turn_caps = build_session_ar_ttft_caps(policy, o, std::nullopt, scale);
            const ArTpotFlags af = eval_ar_slos(
                o.ar_ttfts_ms, o.ar_tpots_ms, o.ar_turn_tpots_ms, eff_ar_ttft_slo_ms, eff_ar_tpot_slo_ms, per_turn_caps);
            ar_primary_ok = o.ar_slo_met.value_or(select_ar_slo_by_mode(af, policy.ar_tpot_slo_mode));
            ar_mean_ok = o.ar_slo_mean_tpot_met.value_or(af.mean_ok);
            ar_strict_max_ok = o.ar_slo_strict_max_tpot_met.value_or(af.strict_max_ok);
            dit_ok = o.dit_slo_met.value_or(
                evaluate_dit_turns_ok(policy, o.dit_turns_ms, o.dit_turn_heights, o.dit_turn_steps, std::nullopt, scale));
            joint_ok = o.joint_slo_met.value_or(ar_primary_ok && dit_ok);
            ++ok_cnt;
            if (joint_ok) ++joint_cnt;
            if (core) {
                ++core_ok_cnt;
                if (joint_ok) ++core_joint_cnt;
                if (o.e2e_ms) {
                    core_ok_e2es.push_back(*o.e2e_ms);
                    core_ok_active_jcts.push_back(o.active_jct_ms.value_or(std::max(0.0, *o.e2e_ms - o.think_time_ms)));
                } else if (o.active_jct_ms) {
                    core_ok_active_jcts.push_back(*o.active_jct_ms);
                }
                core_ok_ttfts.insert(core_ok_ttfts.end(), o.ar_ttfts_ms.begin(), o.ar_ttfts_ms.end());
                core_ok_tpots.insert(core_ok_tpots.end(), o.ar_tpots_ms.begin(), o.ar_tpots_ms.end());
                if (o.turn_records.empty()) core_ok_dits.insert(core_ok_dits.end(), o.dit_turns_ms.begin(), o.dit_turns_ms.end());
            }
        } else if (is_oom) {
            ++oom_cnt;
            if (core) ++core_oom_cnt;
        } else {
            ++err_cnt;
            if (core) ++core_err_cnt;
        }

        const SessionTurnCounts tc = evaluate_session_turn_counts(
            policy, o, std::nullopt, eff_ar_tpot_slo_ms, std::nullopt, scale, joint_ok, ar_primary_ok, dit_ok);
        total_planned_turns += tc.planned_turns;
        total_completed_turns += tc.completed_turns;
        total_turn_joint_ok += tc.joint_ok_turns;
        if (core) {
            core_planned_turns += tc.planned_turns;
            core_completed_turns += tc.completed_turns;
            core_turn_joint_ok += tc.joint_ok_turns;
            core_planned_ar_turns += tc.planned_ar_turns;
            core_turn_ar_ok += tc.ar_ok_turns;
            core_planned_dit_turns += tc.planned_dit_turns;
            core_turn_dit_ok += tc.dit_ok_turns;
            if (tc.planned_ar_turns > 0 || !o.ar_ttfts_ms.empty() || !o.ar_tpots_ms.empty()) {
                ++core_sessions_with_ar;
                if (is_ok && ar_primary_ok) ++core_ar_cnt;
                if (is_ok && ar_mean_ok) ++core_ar_mean_cnt;
                if (is_ok && ar_strict_max_ok) ++core_ar_strict_max_cnt;
            }
            if (tc.planned_dit_turns > 0 || !o.dit_turns_ms.empty()) {
                ++core_sessions_with_dit;
                if (is_ok && dit_ok) ++core_dit_cnt;
            }
        }

        path_a_ships += o.path_a_ships;
        path_b_morphs += o.path_b_morphs;
        path_b_weight_morphs += o.path_b_weight_morphs;
        path_b_local_hot += o.path_b_local_hot;
        preempted_ar += o.preempted_ar_turns;
        total_yields += o.total_yields;
        oom_retries += o.oom_retries;
        cross_node_ships += o.cross_node_ships;
        max_xnode_bytes = std::max(max_xnode_bytes, o.max_cross_node_ship_bytes);

        if (core) {
            std::map<int, const TurnRecordInput*> rec_by_idx;
            int max_rec_idx = -1;
            bool any_turn_bd = false;
            for (const auto& tr : o.turn_records) {
                rec_by_idx[tr.turn_idx] = &tr;
                max_rec_idx = std::max(max_rec_idx, tr.turn_idx);
                if (tr.status == "ok") {
                    if (tr.dit_ms) core_ok_dits.push_back(*tr.dit_ms);
                    if (push_breakdown(tr)) any_turn_bd = true;
                }
            }
            if (!any_turn_bd && is_ok) push_breakdown(o);

            if (!o.turn_records.empty() || (!is_ok && o.planned_turns > 0)) {
                const int n_planned = std::max({o.planned_turns, static_cast<int>(o.turn_records.size()), max_rec_idx + 1});
                int prev_dit_height = 0;
                for (int tidx = 0; tidx < n_planned; ++tidx) {
                    auto& ta = turn_accs[tidx];
                    ++ta.total;
                    auto rit = rec_by_idx.find(tidx);
                    if (rit == rec_by_idx.end()) {
                        ++ta.unreached;
                        continue;
                    }
                    const auto& tr = *(rit->second);
                    const double cap = resolve_turn_ar_ttft_cap_ms(policy, tr, o.quadrant, prev_dit_height, std::nullopt, scale);
                    if (tr.status == "ok") {
                        ++ta.ok;
                        const TurnSloEval tev = evaluate_turn_record_slo(policy, tr, cap, eff_ar_tpot_slo_ms, std::nullopt, scale);
                        if (tev.joint_ok) ++ta.slo_met;
                        if (tr.ar_ttft_ms) ta.ttfts.push_back(*tr.ar_ttft_ms);
                        if (!tr.ar_tpots_ms.empty()) ta.tpots.insert(ta.tpots.end(), tr.ar_tpots_ms.begin(), tr.ar_tpots_ms.end());
                        else if (tr.ar_tpot_p95_ms) ta.tpots.push_back(*tr.ar_tpot_p95_ms);
                        if (tr.dit_ms) ta.dits.push_back(*tr.dit_ms);
                        if (tr.kv_mib) ta.kv_mibs.push_back(*tr.kv_mib);
                        if (tev.has_dit) prev_dit_height = (tr.height > 0) ? tr.height : 512;
                    } else if (tr.status == "oom") {
                        ++ta.oom;
                    }
                }
            }
        }

        auto& ba = ts_buckets[static_cast<int>(std::floor(std::max(0.0, o.arrival_offset_s) / 10.0))];
        ++ba.sessions;
        if (is_ok) ++ba.ok;
        if (is_oom) ++ba.oom;
        if (joint_ok) ++ba.slo_met;
        if (!has_realtime_alpha && o.resident_alpha_sample) {
            ba.alpha_sum += *o.resident_alpha_sample;
            ++ba.alpha_cnt;
        }
        ba.path_a_ships += o.path_a_ships;
        ba.path_b_morphs += o.path_b_morphs;
        ba.path_b_weight_morphs += o.path_b_weight_morphs;
        ba.path_b_local_hot += o.path_b_local_hot;
        ba.yields += o.total_yields;
        if (!o.phase_label.empty()) ++ba.phase_counts[o.phase_label];
        if (is_ok) {
            ba.ttfts.insert(ba.ttfts.end(), o.ar_ttfts_ms.begin(), o.ar_ttfts_ms.end());
            ba.dits.insert(ba.dits.end(), o.dit_turns_ms.begin(), o.dit_turns_ms.end());
        }
    }

    const size_t core_total_dit_units = std::max(core_planned_dit_turns, core_ok_dits.size());
    const size_t n_core_turns = std::max<size_t>(1, core_planned_turns);
    const size_t n_tot_turns = std::max<size_t>(1, total_planned_turns);
    const std::string eff_fam = (policy.model_family == "internvl_u") ? "internvl_u" : "bagel";
    const int eff_steps = (eff_fam == "internvl_u") ? 16 : 20;

    auto pct_or = [](size_t num, size_t den, double empty_val) {
        return (den == 0) ? empty_val : round_1(100.0 * static_cast<double>(num) / static_cast<double>(den));
    };

    nlohmann::json slo_curve = nlohmann::json::object();
    for (const auto& [k_label, k_val] : std::vector<std::pair<std::string, double>>{
             {"1.5x", 1.5}, {"2.0x", 2.0}, {"2.5x", 2.5}, {"3.0x", 3.0}}) {
        const double tpot_k = default_operator_profile().slo_thresholds_ms(k_val, eff_fam).at("ar_tpot_slo_ms") * tpot_scale;
        size_t k_cnt = 0, k_t_ok = 0, k_t_tot = 0;
        for (size_t idx : core_indices) {
            const bool s_ok = evaluate_outcome_at_k(policy, parsed_outcomes[idx], k_val, k_val, scale, tpot_scale);
            if (s_ok) ++k_cnt;
            const auto tck = evaluate_session_turn_counts(policy, parsed_outcomes[idx], k_val, tpot_k, k_val, scale, s_ok, s_ok, s_ok);
            k_t_ok += tck.joint_ok_turns;
            k_t_tot += tck.planned_turns;
        }
        const double eff_rps = round_4(static_cast<double>(k_cnt) / eff_steady_s);
        const double t_frac = static_cast<double>(k_t_ok) / static_cast<double>(std::max<size_t>(1, k_t_tot));
        slo_curve[k_label] = {
            {"attainment_pct", round_1(100.0 * static_cast<double>(k_cnt) / static_cast<double>(n_core))},
            {"effective_slo_throughput_rps", eff_rps},
            {"goodput_rps", eff_rps},
            {"turn_attainment_pct", round_1(100.0 * t_frac)},
            {"turn_goodput_rps", round_4(actual_steady_arrival_qps * t_frac)},
            {"turn_goodput_tps", round_4(static_cast<double>(k_t_ok) / eff_steady_s)},
            {"dit_512_slo_ms", round_2(policy.dit_turn_slo_for(512, eff_steps, k_val) * scale)},
            {"dit_1024_slo_ms", round_2(policy.dit_turn_slo_for(1024, eff_steps, k_val) * scale)},
        };
    }

    nlohmann::json slo_curve_by_dit_k = nlohmann::json::object();
    for (const auto& [k_label, k_dit] : std::vector<std::pair<std::string, double>>{{"2.0x", 2.0}, {"3.0x", 3.0}, {"4.0x", 4.0}}) {
        size_t s_ok_cnt = 0, t_ok_cnt = 0, t_tot_cnt = 0;
        for (size_t idx : core_indices) {
            const bool s_ok = evaluate_outcome_at_k(policy, parsed_outcomes[idx], policy.slo_scale_k, k_dit, scale, tpot_scale);
            if (s_ok) ++s_ok_cnt;
            const auto tck = evaluate_session_turn_counts(policy, parsed_outcomes[idx], std::nullopt, eff_ar_tpot_slo_ms, k_dit, scale, s_ok, s_ok, s_ok);
            t_ok_cnt += tck.joint_ok_turns;
            t_tot_cnt += tck.planned_turns;
        }
        const double t_frac = static_cast<double>(t_ok_cnt) / static_cast<double>(std::max<size_t>(1, t_tot_cnt));
        slo_curve_by_dit_k[k_label] = {
            {"turn_attainment_pct", round_1(100.0 * t_frac)},
            {"turn_goodput_rps", round_4(actual_steady_arrival_qps * t_frac)},
            {"turn_goodput_tps", round_4(static_cast<double>(t_ok_cnt) / eff_steady_s)},
            {"session_attainment_pct", round_1(100.0 * static_cast<double>(s_ok_cnt) / static_cast<double>(n_core))},
            {"session_goodput_rps", round_4(static_cast<double>(s_ok_cnt) / eff_steady_s)},
            {"ar_ttft_slo_ms", round_2(eff_ar_ttft_slo_ms)},
            {"ar_tpot_slo_ms", round_2(eff_ar_tpot_slo_ms)},
            {"dit_512_slo_ms", round_2(policy.dit_turn_slo_for(512, eff_steps, k_dit) * scale)},
            {"dit_1024_slo_ms", round_2(policy.dit_turn_slo_for(1024, eff_steps, k_dit) * scale)},
        };
    }

    nlohmann::json per_turn_stats = nlohmann::json::object();
    for (const auto& [tidx, acc] : turn_accs) {
        per_turn_stats["turn_" + std::to_string(tidx)] = {
            {"total", acc.total},
            {"ok", acc.ok},
            {"oom", acc.oom},
            {"unreached", acc.unreached},
            {"slo_met", acc.slo_met},
            {"slo_attainment_pct", pct_or(static_cast<size_t>(acc.slo_met), static_cast<size_t>(acc.total), 0.0)},
            {"survival_pct", pct_or(static_cast<size_t>(acc.ok), static_cast<size_t>(acc.total), 100.0)},
            {"ar_ttft_p95_ms", percentile_rounded(acc.ttfts, 95.0)},
            {"ar_tpot_p95_ms", percentile_rounded(acc.tpots, 95.0)},
            {"dit_p95_ms", percentile_rounded(acc.dits, 95.0)},
            {"kv_mib_mean", round_2(mean_raw(acc.kv_mibs))},
            {"kv_mib_p95", percentile_rounded(acc.kv_mibs, 95.0)},
        };
    }

    nlohmann::json time_series_10s = nlohmann::json::array();
    for (const auto& [bidx, ba] : ts_buckets) {
        std::string maj_phase;
        int best_cnt = 0;
        for (const auto& [pl, cnt] : ba.phase_counts) {
            if (cnt > best_cnt) {
                best_cnt = cnt;
                maj_phase = pl;
            }
        }
        time_series_10s.push_back({
            {"t_start_s", static_cast<double>(bidx) * 10.0},
            {"t_end_s", static_cast<double>(bidx + 1) * 10.0},
            {"phase_label", maj_phase},
            {"sessions", ba.sessions},
            {"ok", ba.ok},
            {"oom", ba.oom},
            {"slo_met", ba.slo_met},
            {"slo_attainment_pct", pct_or(static_cast<size_t>(ba.slo_met), static_cast<size_t>(ba.sessions), 0.0)},
            {"mean_alpha", (ba.alpha_cnt > 0) ? nlohmann::json(round_3(ba.alpha_sum / static_cast<double>(ba.alpha_cnt))) : nlohmann::json(nullptr)},
            {"path_a_ships", ba.path_a_ships},
            {"path_b_morphs", ba.path_b_morphs},
            {"path_b_weight_morphs", ba.path_b_weight_morphs},
            {"path_b_local_hot", ba.path_b_local_hot},
            {"yields", ba.yields},
            {"ar_ttft_p95_ms", percentile_rounded(ba.ttfts, 95.0)},
            {"dit_p95_ms", percentile_rounded(ba.dits, 95.0)},
        });
    }

    const double steady_joint_goodput_rps = round_4(static_cast<double>(core_joint_cnt) / eff_steady_s);
    const double steady_joint_att_pct = round_1(100.0 * static_cast<double>(core_joint_cnt) / static_cast<double>(n_core));
    const double full_trace_goodput_rps = round_4(static_cast<double>(joint_cnt) / eff_full_s);
    const double full_trace_joint_att_pct = round_1(100.0 * static_cast<double>(joint_cnt) / static_cast<double>(n_tot));
    const double steady_ar_att_pct = pct_or(core_ar_cnt, core_sessions_with_ar, 100.0);
    const double steady_dit_att_pct = pct_or(core_dit_cnt, core_sessions_with_dit, 100.0);
    const double steady_turn_att_frac = static_cast<double>(core_turn_joint_ok) / static_cast<double>(n_core_turns);
    const double full_turn_att_frac = static_cast<double>(total_turn_joint_ok) / static_cast<double>(n_tot_turns);

    auto summarize_bd = [](const std::vector<double>& vals) -> nlohmann::json {
        return {{"mean", round_2(mean_raw(vals))}, {"p95", percentile_rounded(vals, 95.0)}, {"count", vals.size()}};
    };
    auto opt_mean = [](const std::vector<double>& v) -> nlohmann::json {
        return v.empty() ? nlohmann::json(nullptr) : nlohmann::json(round_2(mean_raw(v)));
    };
    const int kv_total_restores = kv_host_swap_ins + kv_recompute_restores;
    const double kv_swap_hit_rate_pct =
        (kv_total_restores > 0)
            ? round_1(100.0 * static_cast<double>(kv_host_swap_ins) / static_cast<double>(kv_total_restores))
            : (policy.kv_eviction_mode == "recompute" ? 0.0 : 100.0);
    const double kv_swap_in_mean_ms =
        (kv_swap_in_sessions_total > 0)
            ? round_2((kv_swap_in_us_total / 1000.0) / static_cast<double>(kv_swap_in_sessions_total))
            : ((kv_swap_in_fallback_weight > 0)
                   ? round_2(kv_swap_in_fallback_ms_weighted / static_cast<double>(kv_swap_in_fallback_weight))
                   : 0.0);
    const double kv_swap_in_p95_ms = round_2(kv_swap_in_p95_ms_max);

    nlohmann::json report = {
        {"policy_name", policy.policy_name},
        {"suite_name", suite_name},
        {"num_gpus", policy.num_gpus},
        {"offered_qps", round_3(offered_qps)},
        {"actual_arrival_qps", round_4(actual_arrival_qps)},
        {"actual_steady_arrival_qps", round_4(actual_steady_arrival_qps)},
        {"wall_seconds", round_2(wall_s)},
        {"total_sessions", n_outcomes},
        {"completed_sessions", ok_cnt},
        {"oom_sessions", oom_cnt},
        {"error_sessions", err_cnt},
        {"survival_rate_pct", pct_or(ok_cnt, n_outcomes, 100.0)},
        {"steady_state_window_mode", eff_window_mode},
        {"steady_window_start_s", round_2(win_start_s)},
        {"steady_window_end_s", round_2(win_end_s)},
        {"steady_state_sessions", steady_sessions_cnt},
        {"steady_sessions_with_ar", core_sessions_with_ar},
        {"steady_sessions_with_dit", core_sessions_with_dit},
        {"steady_state_survival_pct", pct_or(core_ok_cnt, steady_sessions_cnt, 100.0)},
        {"steady_oom_sessions", core_oom_cnt},
        {"total_planned_turns", total_planned_turns},
        {"completed_turns", total_completed_turns},
        {"turn_slo_attainment_pct", round_1(100.0 * full_turn_att_frac)},
        {"turn_slo_goodput_rps", round_4(actual_arrival_qps * full_turn_att_frac)},
        {"steady_planned_turns", core_planned_turns},
        {"steady_completed_turns", core_completed_turns},
        {"steady_turn_survival_pct", pct_or(core_completed_turns, core_planned_turns, 100.0)},
        {"steady_turn_slo_attainment_pct", round_1(100.0 * steady_turn_att_frac)},
        {"steady_turn_ar_slo_attainment_pct", pct_or(core_turn_ar_ok, core_planned_ar_turns, 100.0)},
        {"steady_turn_dit_slo_attainment_pct", pct_or(core_turn_dit_ok, core_planned_dit_turns, 100.0)},
        {"steady_turn_slo_goodput_rps", round_4(actual_steady_arrival_qps * steady_turn_att_frac)},
        {"steady_turn_goodput_tps", round_4(static_cast<double>(core_turn_joint_ok) / eff_steady_s)},
        {"dit_turn_survival_pct", pct_or(core_ok_dits.size(), core_total_dit_units, 100.0)},
        {"joint_slo_goodput_rps", steady_joint_goodput_rps},
        {"steady_joint_slo_goodput_rps", steady_joint_goodput_rps},
        {"effective_slo_throughput_rps", steady_joint_goodput_rps},
        {"steady_state_goodput_rps", steady_joint_goodput_rps},
        {"full_trace_goodput_rps", full_trace_goodput_rps},
        {"raw_wall_goodput_rps", round_4(static_cast<double>(joint_cnt) / wall_s)},
        {"joint_slo_attainment_pct", steady_joint_att_pct},
        {"steady_joint_slo_attainment_pct", steady_joint_att_pct},
        {"steady_state_attainment_pct", steady_joint_att_pct},
        {"full_trace_joint_slo_attainment_pct", full_trace_joint_att_pct},
        {"full_trace_attainment_pct", full_trace_joint_att_pct},
        {"steady_ar_slo_attainment_pct", steady_ar_att_pct},
        {"steady_ar_slo_mean_pct", pct_or(core_ar_mean_cnt, core_sessions_with_ar, 100.0)},
        {"steady_ar_slo_strict_max_pct", pct_or(core_ar_strict_max_cnt, core_sessions_with_ar, 100.0)},
        {"steady_dit_slo_attainment_pct", steady_dit_att_pct},
        {"ar_slo_attainment_pct", steady_ar_att_pct},
        {"dit_slo_attainment_pct", steady_dit_att_pct},
        {"active_jct_cdf_points", build_improper_cdf_points(core_ok_active_jcts, steady_sessions_cnt)},
        {"e2e_cdf_points", build_improper_cdf_points(core_ok_e2es, steady_sessions_cnt)},
        {"dit_cdf_points", build_improper_cdf_points(core_ok_dits, core_total_dit_units)},
        {"latency_breakdown_ms",
         {{"queue_ms", summarize_bd(bd_queue_ms)},
          {"h2d_weight_ms", summarize_bd(bd_h2d_weight_ms)},
          {"kv_transfer_ms", summarize_bd(bd_kv_transfer_ms)},
          {"vae_ms", summarize_bd(bd_vae_ms)},
          {"preempt_yield_ms", summarize_bd(bd_preempt_yield_ms)}}},
        {"nvml_sm_util_mean_pct", opt_mean(sm_util_samples)},
        {"nvml_mem_util_mean_pct", opt_mean(mem_util_samples)},
        {"effective_hbm_util_mean_pct", opt_mean(eff_hbm_util_samples)},
        {"cost_model_mode", policy.cost_model_mode},
        {"gpu_queue_mode", policy.gpu_queue_mode},
        {"kv_eviction_mode", policy.kv_eviction_mode},
        {"queue_reorders_total", 0},
        {"queue_memory_bypasses_total", 0},
        {"queue_starvation_promotions_total", 0},
        {"peak_gpu_reserved_mib", round_2(peak_res_mib)},
        {"peak_nvml_used_mib", round_2(peak_nvml_mib)},
        {"peak_pytorch_reserved_mib", round_2(peak_pytorch_res_mib)},
        {"vmm_physical_pool_mib", round_2(max_vmm_pool_mib)},
        {"host_shmem_delta_gib", host_shmem_delta_gib},
        {"kv_host_swap_outs", kv_host_swap_outs},
        {"kv_host_swap_ins", kv_host_swap_ins},
        {"kv_host_swap_sessions", kv_host_swap_sessions},
        {"kv_host_swap_regions", kv_host_swap_regions},
        {"kv_recompute_events", kv_recompute_restores},
        {"kv_recompute_evictions", kv_recompute_evictions},
        {"kv_swap_hit_rate_pct", kv_swap_hit_rate_pct},
        {"kv_swap_in_mean_ms", kv_swap_in_mean_ms},
        {"kv_swap_in_p95_ms", kv_swap_in_p95_ms},
        {"kv_recompute_total_ms", round_2(kv_recompute_total_ms)},
        {"kv_saved_recompute_ms", 0.0},
        {"vmm_overflow_creates", overflow_creates},
        {"vmm_super_to_fine_carves", carves},
        {"vmm_expert_evictions_for_kv", evict_kv},
        {"vmm_expert_evictions_for_transient", evict_tr},
        {"path_a_ships", path_a_ships},
        {"path_b_morphs", path_b_morphs},
        {"path_b_weight_morphs", path_b_weight_morphs},
        {"path_b_local_hot", path_b_local_hot},
        {"preempted_ar_count", preempted_ar},
        {"total_yields", total_yields},
        {"worker_oom_count", worker_ooms},
        {"oom_retry_count", oom_retries},
        {"cross_node_ships", cross_node_ships},
        {"max_cross_node_ship_bytes", max_xnode_bytes},
        {"slo_config",
         {{"k_ar", policy.slo_scale_k},
          {"k_dit", policy.dit_slo_scale_k},
          {"ar_ttft_slo_ms", round_2(eff_ar_ttft_slo_ms)},
          {"ar_ttft_slo_text_ms", round_2(policy.ar_ttft_slo_for(false, 0, 512) * scale)},
          {"ar_ttft_slo_img512_ms", round_2(policy.ar_ttft_slo_for(true, 1, 512) * scale)},
          {"ar_ttft_slo_img1024_ms", round_2(policy.ar_ttft_slo_for(true, 1, 1024) * scale)},
          {"ar_ttft_modality_normalized", true},
          {"ar_tpot_slo_ms", round_2(eff_ar_tpot_slo_ms)},
          {"ar_tpot_slo_mode", policy.ar_tpot_slo_mode},
          {"dit_512_slo_ms", round_2(policy.dit_turn_slo_for(512, eff_steps) * scale)},
          {"dit_1024_slo_ms", round_2(policy.dit_turn_slo_for(1024, eff_steps) * scale)},
          {"cot_dit_decoupled", true},
          {"primary_granularity", "turn_level"},
          {"turn_oom_accounting", "planned_turns_denominator"},
          {"cost_model_mode", policy.cost_model_mode},
          {"gpu_queue_mode", policy.gpu_queue_mode},
          {"kv_eviction_mode", policy.kv_eviction_mode}}},
        {"slo_curve_by_k", slo_curve},
        {"slo_curve_by_dit_k", slo_curve_by_dit_k},
        {"per_turn_stats", per_turn_stats},
        {"time_series_10s", time_series_10s},
        {"status", (err_cnt == 0) ? "ok" : "check_failed"},
    };
    put_dist_stats(report, "ar_ttft", core_ok_ttfts);
    put_dist_stats(report, "ar_tpot", core_ok_tpots);
    put_dist_stats(report, "dit_turn", core_ok_dits);
    put_dist_stats(report, "session_e2e", core_ok_e2es);
    put_dist_stats(report, "active_jct", core_ok_active_jcts);
    put_failure_quantiles(report, "all_session_active_jct", core_ok_active_jcts, steady_sessions_cnt);
    put_failure_quantiles(report, "all_session_e2e", core_ok_e2es, steady_sessions_cnt);
    put_failure_quantiles(report, "all_session_dit", core_ok_dits, core_total_dit_units);

    if (include_sessions) report["sessions"] = outcomes_array;
    if (sim_extra_fields.is_object()) {
        for (auto it = sim_extra_fields.begin(); it != sim_extra_fields.end(); ++it) {
            if (it.key() == "alpha_timeline" || it.key() == "nvml_sm_util_mean_pct" ||
                it.key() == "nvml_mem_util_mean_pct" || it.key() == "effective_hbm_util_mean_pct") {
                continue;
            }
            report[it.key()] = it.value();
        }
    }
    return report;
}

}  // namespace morphserve::control
