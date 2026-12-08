#include "morphserve/control/performance_atlas.hpp"

#include <algorithm>
#include <cmath>

namespace morphserve::control {

namespace {

inline double sanitize_alpha(double alpha_g) noexcept {
    return std::isfinite(alpha_g) ? std::clamp(alpha_g, 0.0, 1.0) : 0.0;
}

inline double sanitize_nonneg(double v) noexcept {
    return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

}  // namespace

nlohmann::json AtlasMorphEntry::to_json() const {
    return {
        {"model_family", model_family},
        {"resolution", resolution},
        {"alpha_g", alpha_g},
        {"is_post_evict", is_post_evict},
        {"raw_h2d_ms", raw_h2d_ms},
        {"exposed_stall_ms", exposed_stall_ms},
        {"map_ms", map_ms},
    };
}

AtlasMorphEntry AtlasMorphEntry::from_json(const nlohmann::json& j) {
    AtlasMorphEntry e;
    e.model_family = j.value("model_family", "bagel");
    e.resolution = j.value("resolution", 512);
    e.alpha_g = j.value("alpha_g", 0.0);
    e.is_post_evict = j.value("is_post_evict", false);
    e.raw_h2d_ms = j.value("raw_h2d_ms", 0.0);
    e.exposed_stall_ms = j.value("exposed_stall_ms", 0.0);
    e.map_ms = j.value("map_ms", 0.0);
    return e;
}

nlohmann::json AtlasColocStretchEntry::to_json() const {
    return {
        {"model_family", model_family},
        {"resolution", resolution},
        {"colocated_ar_b", colocated_ar_b},
        {"step_stretch_factor", step_stretch_factor},
    };
}

AtlasColocStretchEntry AtlasColocStretchEntry::from_json(const nlohmann::json& j) {
    AtlasColocStretchEntry e;
    e.model_family = j.value("model_family", "bagel");
    e.resolution = j.value("resolution", 512);
    e.colocated_ar_b = j.value("colocated_ar_b", 0);
    e.step_stretch_factor = j.value("step_stretch_factor", 1.0);
    return e;
}

PerformanceAtlas PerformanceAtlas::a100_default() {
    PerformanceAtlas atlas;
    atlas.hardware_tag_ = "A100_40GB_PCIe_Stage1";
    atlas.ref_solo_h2d_gbps_ = 11.04;
    atlas.ref_bagel_expert_bytes_ = 12446LL * kMiB;
    atlas.ref_num_layers_ = 28;

    // Live Stage-1 v2 A100 measured solo VMM H2D bandwidth = 11.04 GB/s (12,446.63 MiB -> 1,182.22 ms raw),
    // full-expert cuMemMap/cuMemSetAccess = 11.41 ms (`module1-report.json` & `vmm-bench.json`).
    constexpr double kRawFull = 1182.22;
    constexpr double kMapFull = 11.41;

    // Live Wave-2 A100 sparse anchor points (`module1-report.json`): BAGEL 1024^2 steady.
    // alpha=0.00 -> 194.30 ms (83.6% hidden); alpha=0.50 -> 48.46 ms; alpha=1.00 -> 0.00 ms.
    // Intermediate points alpha in {0.25, 0.625, 0.75} are strictly held out for out-of-sample (OOS) evaluation.
    atlas.morph_entries_.push_back({"bagel", 1024, 0.00, false, kRawFull, 194.30, kMapFull});
    atlas.morph_entries_.push_back({"bagel", 1024, 0.50, false, 0.50 * kRawFull, 48.46, 0.50 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 1024, 1.00, false, 0.00, 0.00, 0.00});

    // Live Stage-1 v2 A100 measurements: BAGEL 1024^2 post-eviction.
    // alpha=0.75 incurs 280.90 ms wall delta (0% hidden due to VMM remap/eviction contention).
    atlas.morph_entries_.push_back({"bagel", 1024, 0.00, true, kRawFull, kRawFull, kMapFull});
    atlas.morph_entries_.push_back({"bagel", 1024, 0.50, true, 0.50 * kRawFull, 0.50 * kRawFull, 0.50 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 1024, 0.75, true, 0.25 * kRawFull, 280.90, 0.25 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 1024, 1.00, true, 0.00, 0.00, 0.00});

    // Live Wave-2 A100 sparse anchor points (`module1-report.json`): BAGEL 512^2 steady.
    // alpha=0.75 -> 37.84 ms, alpha=0.50 -> 339.13 ms, alpha=0.00 -> 967.46 ms.
    // Intermediate points alpha in {0.625, 0.375, 0.25} are strictly held out for OOS evaluation.
    atlas.morph_entries_.push_back({"bagel", 512, 0.00, false, kRawFull, 967.46, kMapFull});
    atlas.morph_entries_.push_back({"bagel", 512, 0.50, false, 0.50 * kRawFull, 339.13, 0.50 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 512, 0.75, false, 0.25 * kRawFull, 37.84, 0.25 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 512, 1.00, false, 0.00, 0.00, 0.00});

    // Post-eviction 512^2 conservative zero-overlap curve.
    atlas.morph_entries_.push_back({"bagel", 512, 0.00, true, kRawFull, kRawFull, kMapFull});
    atlas.morph_entries_.push_back({"bagel", 512, 0.50, true, 0.50 * kRawFull, 0.50 * kRawFull, 0.50 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 512, 0.75, true, 0.25 * kRawFull, 0.25 * kRawFull, 0.25 * kMapFull});
    atlas.morph_entries_.push_back({"bagel", 512, 1.00, true, 0.00, 0.00, 0.00});

    // 3rd axis: Colocated AR microbatch preemption stretch grounded in live A100 M4 benchmarks
    // (packed [B, d] AR decode: B=1 -> 50.64 ms, B=8 -> 75.40 ms per yield under layer-chunk EDF).
    // Sublinear growth in B reflects single weight-read batch amortization across colocated AR tasks.
    atlas.coloc_entries_.push_back({"bagel", 512, 0, 1.00});
    atlas.coloc_entries_.push_back({"bagel", 512, 1, 1.48});
    atlas.coloc_entries_.push_back({"bagel", 512, 2, 1.54});
    atlas.coloc_entries_.push_back({"bagel", 512, 4, 1.68});
    atlas.coloc_entries_.push_back({"bagel", 512, 8, 1.92});

    atlas.coloc_entries_.push_back({"bagel", 1024, 0, 1.00});
    atlas.coloc_entries_.push_back({"bagel", 1024, 1, 1.24});
    atlas.coloc_entries_.push_back({"bagel", 1024, 2, 1.27});
    atlas.coloc_entries_.push_back({"bagel", 1024, 4, 1.33});
    atlas.coloc_entries_.push_back({"bagel", 1024, 8, 1.44});

    atlas.rebuild_index();
    return atlas;
}

int64_t PerformanceAtlas::ref_expert_bytes_for(const std::string& model_family) const noexcept {
    if (auto it = ref_family_expert_bytes_.find(model_family); it != ref_family_expert_bytes_.end()) {
        return it->second;
    }
    if (model_family == "bagel") {
        return ref_bagel_expert_bytes_;
    }
    return 0;
}

void PerformanceAtlas::set_family_ref_expert_bytes(const std::string& model_family, int64_t bytes) {
    if (bytes > 0) {
        ref_family_expert_bytes_[model_family] = bytes;
        if (model_family == "bagel") {
            ref_bagel_expert_bytes_ = bytes;
        }
    } else {
        ref_family_expert_bytes_.erase(model_family);
    }
}

void PerformanceAtlas::add_morph_entry(AtlasMorphEntry entry) {
    morph_entries_.push_back(std::move(entry));
    rebuild_morph_index();
}

void PerformanceAtlas::add_coloc_entry(AtlasColocStretchEntry entry) {
    coloc_entries_.push_back(std::move(entry));
    rebuild_coloc_index();
}

void PerformanceAtlas::rebuild_index() {
    rebuild_morph_index();
    rebuild_coloc_index();
}

void PerformanceAtlas::rebuild_morph_index() {
    morph_index_.clear();
    for (const auto& raw : morph_entries_) {
        AtlasMorphEntry e = raw;
        e.alpha_g = sanitize_alpha(e.alpha_g);
        e.raw_h2d_ms = sanitize_nonneg(e.raw_h2d_ms);
        e.exposed_stall_ms = sanitize_nonneg(e.exposed_stall_ms);
        e.map_ms = sanitize_nonneg(e.map_ms);

        MorphGroup* grp = nullptr;
        for (auto& g : morph_index_) {
            if (g.model_family == e.model_family && g.is_post_evict == e.is_post_evict) {
                grp = &g;
                break;
            }
        }
        if (!grp) {
            morph_index_.push_back(MorphGroup{e.model_family, e.is_post_evict, {}});
            grp = &morph_index_.back();
        }
        MorphResSlice* slice = nullptr;
        for (auto& sl : grp->by_res) {
            if (sl.resolution == e.resolution) {
                slice = &sl;
                break;
            }
        }
        if (!slice) {
            grp->by_res.push_back(MorphResSlice{e.resolution, {}});
            slice = &grp->by_res.back();
        }
        slice->entries.push_back(std::move(e));
    }
    std::sort(morph_index_.begin(), morph_index_.end(), [](const MorphGroup& a, const MorphGroup& b) {
        if (a.model_family != b.model_family) return a.model_family < b.model_family;
        return static_cast<int>(a.is_post_evict) < static_cast<int>(b.is_post_evict);
    });
    for (auto& g : morph_index_) {
        std::sort(g.by_res.begin(), g.by_res.end(), [](const MorphResSlice& a, const MorphResSlice& b) {
            return a.resolution < b.resolution;
        });
        for (auto& sl : g.by_res) {
            std::sort(sl.entries.begin(), sl.entries.end(), [](const AtlasMorphEntry& a, const AtlasMorphEntry& b) {
                return a.alpha_g < b.alpha_g;
            });
        }
    }
}

void PerformanceAtlas::rebuild_coloc_index() {
    coloc_index_.clear();
    for (const auto& raw : coloc_entries_) {
        AtlasColocStretchEntry e = raw;
        e.step_stretch_factor = std::isfinite(e.step_stretch_factor) ? std::max(1.0, e.step_stretch_factor) : 1.0;

        ColocGroup* grp = nullptr;
        for (auto& g : coloc_index_) {
            if (g.model_family == e.model_family) {
                grp = &g;
                break;
            }
        }
        if (!grp) {
            coloc_index_.push_back(ColocGroup{e.model_family, {}});
            grp = &coloc_index_.back();
        }
        ColocResSlice* slice = nullptr;
        for (auto& sl : grp->by_res) {
            if (sl.resolution == e.resolution) {
                slice = &sl;
                break;
            }
        }
        if (!slice) {
            grp->by_res.push_back(ColocResSlice{e.resolution, {}});
            slice = &grp->by_res.back();
        }
        slice->entries.push_back(std::move(e));
    }
    std::sort(coloc_index_.begin(), coloc_index_.end(), [](const ColocGroup& a, const ColocGroup& b) {
        return a.model_family < b.model_family;
    });
    for (auto& g : coloc_index_) {
        std::sort(g.by_res.begin(), g.by_res.end(), [](const ColocResSlice& a, const ColocResSlice& b) {
            return a.resolution < b.resolution;
        });
        for (auto& sl : g.by_res) {
            std::sort(sl.entries.begin(), sl.entries.end(), [](const AtlasColocStretchEntry& a, const AtlasColocStretchEntry& b) {
                return a.colocated_ar_b < b.colocated_ar_b;
            });
        }
    }
}

const PerformanceAtlas::MorphGroup* PerformanceAtlas::find_morph_group(
    const std::string& model_family,
    bool is_post_evict) const noexcept {
    for (const auto& g : morph_index_) {
        if (g.model_family == model_family && g.is_post_evict == is_post_evict) {
            return &g;
        }
    }
    return nullptr;
}

const PerformanceAtlas::ColocGroup* PerformanceAtlas::find_coloc_group(
    const std::string& model_family) const noexcept {
    for (const auto& g : coloc_index_) {
        if (g.model_family == model_family) {
            return &g;
        }
    }
    return nullptr;
}

bool PerformanceAtlas::interpolate_alpha_in_slice(
    const MorphResSlice& slice,
    double alpha_g,
    MorphStallEstimate* out) noexcept {
    const auto& pts = slice.entries;
    if (pts.empty()) {
        return false;
    }
    const double a = sanitize_alpha(alpha_g);
    const AtlasMorphEntry* lo = &pts.front();
    const AtlasMorphEntry* hi = &pts.back();
    if (a <= lo->alpha_g) {
        hi = lo;
    } else if (a >= hi->alpha_g) {
        lo = hi;
    } else {
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            if (a >= pts[i].alpha_g && a <= pts[i + 1].alpha_g) {
                lo = &pts[i];
                hi = &pts[i + 1];
                break;
            }
        }
    }
    const double span = hi->alpha_g - lo->alpha_g;
    const double t = (span > 1e-9) ? std::clamp((a - lo->alpha_g) / span, 0.0, 1.0) : 0.0;
    const double raw_ms = lo->raw_h2d_ms * (1.0 - t) + hi->raw_h2d_ms * t;
    const double stall_ms = lo->exposed_stall_ms * (1.0 - t) + hi->exposed_stall_ms * t;
    const double map_ms = lo->map_ms * (1.0 - t) + hi->map_ms * t;
    out->raw_h2d_ms = std::max(0.0, raw_ms);
    out->exposed_stall_ms = std::max(0.0, stall_ms);
    out->map_ms = std::max(0.0, map_ms);
    out->hidden_frac = (raw_ms > 1e-9) ? std::clamp(1.0 - stall_ms / raw_ms, 0.0, 1.0) : 1.0;
    out->from_atlas = true;
    return true;
}

double PerformanceAtlas::interpolate_coloc_in_slice(
    const ColocResSlice& slice,
    int colocated_ar_b) noexcept {
    const auto& pts = slice.entries;
    if (pts.empty()) return 1.0;
    if (colocated_ar_b <= pts.front().colocated_ar_b) return pts.front().step_stretch_factor;
    if (colocated_ar_b >= pts.back().colocated_ar_b) return pts.back().step_stretch_factor;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        if (colocated_ar_b >= pts[i].colocated_ar_b && colocated_ar_b <= pts[i + 1].colocated_ar_b) {
            const double span = static_cast<double>(pts[i + 1].colocated_ar_b - pts[i].colocated_ar_b);
            const double t = (span > 1e-9)
                                 ? static_cast<double>(colocated_ar_b - pts[i].colocated_ar_b) / span
                                 : 0.0;
            return pts[i].step_stretch_factor * (1.0 - t) + pts[i + 1].step_stretch_factor * t;
        }
    }
    return pts.back().step_stretch_factor;
}

MorphStallEstimate PerformanceAtlas::estimate_legacy_analytical(
    double alpha_g,
    int64_t gen_expert_bytes,
    double bw_h2d_gbps,
    double dit_step1_ms,
    double map_overhead_ms_full,
    double overlap_efficiency) {
    const double alpha = sanitize_alpha(alpha_g);
    const double missing_bytes = (1.0 - alpha) * static_cast<double>(std::max<int64_t>(0, gen_expert_bytes));
    if (missing_bytes <= 0.0) {
        return MorphStallEstimate{0.0, 0.0, 0.0, 1.0, false};
    }
    const double eff_bw = std::isfinite(bw_h2d_gbps) ? std::max(0.1, bw_h2d_gbps) : 0.1;
    const double raw_h2d_ms = (missing_bytes / 1e9) / eff_bw * 1000.0;
    const double map_ms = sanitize_nonneg(map_overhead_ms_full) * (1.0 - alpha);
    const double resident_compute_ms = sanitize_nonneg(overlap_efficiency) * alpha * sanitize_nonneg(dit_step1_ms);
    const double exposed_stall_ms = std::max(0.0, raw_h2d_ms - resident_compute_ms);
    const double hidden_frac = (raw_h2d_ms > 1e-9) ? std::clamp(1.0 - exposed_stall_ms / raw_h2d_ms, 0.0, 1.0) : 1.0;
    return MorphStallEstimate{raw_h2d_ms, exposed_stall_ms, map_ms, hidden_frac, false};
}

MorphStallEstimate PerformanceAtlas::estimate_pipeline_analytical(
    double alpha_g,
    bool is_post_evict,
    int64_t gen_expert_bytes,
    double bw_h2d_gbps,
    double dit_step1_ms,
    double map_overhead_ms_full,
    double overlap_efficiency,
    int num_layers) {
    const double alpha = sanitize_alpha(alpha_g);
    const double missing_bytes = (1.0 - alpha) * static_cast<double>(std::max<int64_t>(0, gen_expert_bytes));
    if (missing_bytes <= 0.0) {
        return MorphStallEstimate{0.0, 0.0, 0.0, 1.0, false};
    }
    const double eff_bw = std::isfinite(bw_h2d_gbps) ? std::max(0.1, bw_h2d_gbps) : 0.1;
    const double raw_h2d_ms = (missing_bytes / 1e9) / eff_bw * 1000.0;
    const double map_ms = sanitize_nonneg(map_overhead_ms_full) * (1.0 - alpha);
    const double L = static_cast<double>(std::max(1, num_layers));
    const double p = alpha * L;
    const double m = (1.0 - alpha) * L;
    if (is_post_evict && p < 1.0) {
        // Cold post-eviction remap with zero resident prefix (p < 1) exposes full H2D latency.
        // When alpha > 0 (p >= 1), retained prefix layers 0..p-1 still hide H2D per exact flow-shop.
        return MorphStallEstimate{raw_h2d_ms, raw_h2d_ms, map_ms, 0.0, false};
    }
    // Exact 2-stage flow-shop recurrence for m >= 1 (m == 0 returns above):
    // retained prefix layers 0..p-1 and streamed layers 0..m-2 overlap H2D with zero heuristic scaling.
    const double h = raw_h2d_ms / std::max(1e-6, m);
    const double h_head = (m >= 1.0) ? h : raw_h2d_ms;
    const double c_eff = sanitize_nonneg(overlap_efficiency) * (sanitize_nonneg(dit_step1_ms) / L);
    const double stall_head = h_head - p * c_eff;
    const double overlap_ms = (p + std::max(0.0, m - 1.0)) * c_eff;
    const double stall_tail = m * h - overlap_ms;
    const double exposed_stall_ms = std::max({0.0, stall_head, stall_tail});
    const double hidden_frac = (raw_h2d_ms > 1e-9) ? std::clamp(1.0 - exposed_stall_ms / raw_h2d_ms, 0.0, 1.0) : 1.0;
    return MorphStallEstimate{raw_h2d_ms, exposed_stall_ms, map_ms, hidden_frac, false};
}

MorphStallEstimate PerformanceAtlas::estimate_morph_stall(
    const std::string& model_family,
    int resolution,
    double alpha_g,
    bool is_post_evict,
    int64_t gen_expert_bytes,
    double bw_h2d_gbps,
    double dit_step1_ms,
    double map_overhead_ms_full,
    double overlap_efficiency,
    int num_layers) const {
    const double alpha = sanitize_alpha(alpha_g);
    if (alpha >= 1.0 - 1e-9 || gen_expert_bytes <= 0) {
        return MorphStallEstimate{0.0, 0.0, 0.0, 1.0, true};
    }

    // Check whether the query matches the calibrated hardware/model envelope.
    // For BAGEL, enforce the calibrated `ref_bagel_expert_bytes_` (+/-5%) envelope so synthetic/unit-test
    // expert sizes fall back to the pipeline analytical model. For non-BAGEL families, match against
    // `ref_family_expert_bytes_` if explicitly registered, or allow populated entries for that `model_family`.
    const int64_t ref_bytes = ref_expert_bytes_for(model_family);
    const bool bytes_match =
        (ref_bytes > 0)
            ? (std::abs(static_cast<double>(gen_expert_bytes - ref_bytes)) / static_cast<double>(ref_bytes) <= 0.05)
            : (model_family != "bagel");
    const bool bw_match =
        std::isfinite(bw_h2d_gbps) &&
        (ref_solo_h2d_gbps_ > 0.0) &&
        (std::abs(bw_h2d_gbps - ref_solo_h2d_gbps_) / ref_solo_h2d_gbps_ <= 0.30);

    if (bytes_match && bw_match) {
        if (const MorphGroup* grp = find_morph_group(model_family, is_post_evict);
            grp != nullptr && !grp->by_res.empty()) {
            const auto& slices = grp->by_res;
            size_t lo_idx = 0;
            size_t hi_idx = slices.size() - 1;
            if (resolution <= slices.front().resolution) {
                hi_idx = 0;
            } else if (resolution >= slices.back().resolution) {
                lo_idx = hi_idx;
            } else {
                for (size_t i = 0; i + 1 < slices.size(); ++i) {
                    if (resolution >= slices[i].resolution && resolution <= slices[i + 1].resolution) {
                        lo_idx = i;
                        hi_idx = i + 1;
                        break;
                    }
                }
            }
            MorphStallEstimate est_lo{};
            MorphStallEstimate est_hi{};
            if (interpolate_alpha_in_slice(slices[lo_idx], alpha, &est_lo) &&
                interpolate_alpha_in_slice(slices[hi_idx], alpha, &est_hi)) {
                const int lo_res = slices[lo_idx].resolution;
                const int hi_res = slices[hi_idx].resolution;
                const double r_span = static_cast<double>(hi_res - lo_res);
                const double rt =
                    (r_span > 1e-9) ? std::clamp(static_cast<double>(resolution - lo_res) / r_span, 0.0, 1.0) : 0.0;
                MorphStallEstimate est;
                est.raw_h2d_ms = est_lo.raw_h2d_ms * (1.0 - rt) + est_hi.raw_h2d_ms * rt;
                est.exposed_stall_ms = est_lo.exposed_stall_ms * (1.0 - rt) + est_hi.exposed_stall_ms * rt;
                est.map_ms = est_lo.map_ms * (1.0 - rt) + est_hi.map_ms * rt;
                // Adjust additively for minor PCIe H2D bandwidth drift within envelope:
                // only the H2D transfer portion shifts while GPU DiT compute overlap stays fixed.
                const double bw_scale = ref_solo_h2d_gbps_ / std::max(0.1, bw_h2d_gbps);
                const double raw0 = est.raw_h2d_ms;
                est.raw_h2d_ms = raw0 * bw_scale;
                est.exposed_stall_ms = std::clamp(
                    est.exposed_stall_ms + raw0 * (bw_scale - 1.0), 0.0, est.raw_h2d_ms);
                est.hidden_frac =
                    (est.raw_h2d_ms > 1e-9) ? std::clamp(1.0 - est.exposed_stall_ms / est.raw_h2d_ms, 0.0, 1.0) : 1.0;
                est.from_atlas = true;
                return est;
            }
        }
    }

    return estimate_pipeline_analytical(
        alpha,
        is_post_evict,
        gen_expert_bytes,
        bw_h2d_gbps,
        dit_step1_ms,
        map_overhead_ms_full,
        overlap_efficiency,
        num_layers);
}

double PerformanceAtlas::dit_step_stretch_factor(
    const std::string& model_family,
    int resolution,
    int colocated_ar_b) const {
    if (colocated_ar_b <= 0) {
        return 1.0;
    }
    const ColocGroup* grp = find_coloc_group(model_family);
    if (grp == nullptr || grp->by_res.empty()) {
        // Analytical sublinear preemption stretch fallback for uncalibrated models.
        const double b = static_cast<double>(colocated_ar_b);
        const double base_pen = (resolution >= 1024) ? 0.22 : 0.44;
        return 1.0 + base_pen * (1.0 + 0.14 * std::log2(b));
    }

    const auto& slices = grp->by_res;
    if (resolution <= slices.front().resolution) {
        return interpolate_coloc_in_slice(slices.front(), colocated_ar_b);
    }
    if (resolution >= slices.back().resolution) {
        return interpolate_coloc_in_slice(slices.back(), colocated_ar_b);
    }
    size_t lo_idx = 0;
    size_t hi_idx = slices.size() - 1;
    for (size_t i = 0; i + 1 < slices.size(); ++i) {
        if (resolution >= slices[i].resolution && resolution <= slices[i + 1].resolution) {
            lo_idx = i;
            hi_idx = i + 1;
            break;
        }
    }
    const double f_lo = interpolate_coloc_in_slice(slices[lo_idx], colocated_ar_b);
    const double f_hi = interpolate_coloc_in_slice(slices[hi_idx], colocated_ar_b);
    const double span = static_cast<double>(slices[hi_idx].resolution - slices[lo_idx].resolution);
    const double rt = (span > 1e-9) ? static_cast<double>(resolution - slices[lo_idx].resolution) / span : 0.0;
    return f_lo * (1.0 - rt) + f_hi * rt;
}

nlohmann::json PerformanceAtlas::to_json() const {
    nlohmann::json morph_j = nlohmann::json::array();
    for (const auto& e : morph_entries_) {
        morph_j.push_back(e.to_json());
    }
    nlohmann::json coloc_j = nlohmann::json::array();
    for (const auto& e : coloc_entries_) {
        coloc_j.push_back(e.to_json());
    }
    nlohmann::json out = {
        {"hardware_tag", hardware_tag_},
        {"ref_solo_h2d_gbps", ref_solo_h2d_gbps_},
        {"ref_bagel_expert_bytes", ref_bagel_expert_bytes_},
        {"ref_num_layers", ref_num_layers_},
        {"morph_entries", std::move(morph_j)},
        {"coloc_entries", std::move(coloc_j)},
    };
    if (!ref_family_expert_bytes_.empty()) {
        out["ref_family_expert_bytes"] = ref_family_expert_bytes_;
    }
    return out;
}

PerformanceAtlas PerformanceAtlas::from_json(const nlohmann::json& j) {
    PerformanceAtlas atlas;
    atlas.hardware_tag_ = j.value("hardware_tag", "custom");
    atlas.ref_solo_h2d_gbps_ = j.value("ref_solo_h2d_gbps", 11.04);
    atlas.ref_bagel_expert_bytes_ = j.value("ref_bagel_expert_bytes", 12446LL * kMiB);
    atlas.ref_num_layers_ = j.value("ref_num_layers", 28);
    if (j.contains("ref_family_expert_bytes") && j["ref_family_expert_bytes"].is_object()) {
        for (auto it = j["ref_family_expert_bytes"].begin(); it != j["ref_family_expert_bytes"].end(); ++it) {
            if (it.value().is_number()) {
                const int64_t val = it.value().get<int64_t>();
                if (val > 0) atlas.ref_family_expert_bytes_[it.key()] = val;
            }
        }
    }
    if (j.contains("morph_entries") && j["morph_entries"].is_array()) {
        atlas.morph_entries_.reserve(j["morph_entries"].size());
        for (const auto& item : j["morph_entries"]) {
            atlas.morph_entries_.push_back(AtlasMorphEntry::from_json(item));
        }
    }
    if (j.contains("coloc_entries") && j["coloc_entries"].is_array()) {
        atlas.coloc_entries_.reserve(j["coloc_entries"].size());
        for (const auto& item : j["coloc_entries"]) {
            atlas.coloc_entries_.push_back(AtlasColocStretchEntry::from_json(item));
        }
    }
    atlas.rebuild_index();
    return atlas;
}

}  // namespace morphserve::control
