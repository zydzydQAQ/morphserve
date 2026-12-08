#pragma once

#include <cstddef>
#include <mutex>
#include <vector>

namespace morphserve::control {

// GIL-free EDF & adaptive layer-chunk preemption controller for `UnifiedPreemptiveScheduler`.
class PreemptEdfController {
public:
    PreemptEdfController(
        int num_layers = 28,
        double tpot_slo_ms = 101.4,
        double guard_ms = 12.0,
        double init_layer_ms = 10.5,
        double init_ar_step_ms = 51.0,
        int max_microbatch_cap = 8) noexcept;
    PreemptEdfController(const PreemptEdfController& other) noexcept;
    PreemptEdfController& operator=(const PreemptEdfController& other) noexcept;
    PreemptEdfController(PreemptEdfController&& other) noexcept;
    PreemptEdfController& operator=(PreemptEdfController&& other) noexcept;

    int num_layers() const noexcept;
    double tpot_slo_ms() const noexcept;
    double guard_ms() const noexcept;
    double ema_layer_ms() const noexcept;
    double ema_ar_step_ms() const noexcept;
    double ema_ar_per_extra_ms() const noexcept;
    double predicted_ar_step_ms(int batch_width = 1) const noexcept;
    double coalesce_window_ms(int cand_batch_width = 2) const noexcept;
    int max_microbatch_cap() const noexcept;

    void set_tpot_slo_ms(double v) noexcept;
    void set_guard_ms(double v) noexcept;
    void set_ema_layer_ms(double v) noexcept;
    void set_ema_ar_step_ms(double v) noexcept;
    void set_ema_ar_per_extra_ms(double v) noexcept;
    void set_max_microbatch_cap(int v) noexcept;

    int compute_adaptive_chunk_layers(
        double override_tpot_slo_ms = -1.0,
        int active_batch_width = 1) const noexcept;
    double record_layer_sample(double layer_dt_ms) noexcept;
    double record_ar_batch_sample(double batch_dt_ms) noexcept;
    double record_ar_batch_sample_width(double batch_dt_ms, int batch_width) noexcept;
    bool should_yield_now(
        double now_s,
        double earliest_deadline_s,
        double next_unit_ms,
        int active_batch_width = 1) const noexcept;

    // Given task `deadlines_s` (arbitrary order), partitions indices into `{due_edf_order, deferred_order}`.
    void select_edf_microbatch(
        double now_s,
        const double* deadlines_s,
        size_t num_tasks,
        bool force_all_urgent,
        std::vector<size_t>& out_due_indices,
        std::vector<size_t>& out_deferred_indices) const;

private:
    double predicted_ar_step_ms_locked(int batch_width) const noexcept;
    double coalesce_window_ms_locked(int cand_batch_width) const noexcept;
    int compute_adaptive_chunk_layers_locked(
        double override_tpot_slo_ms,
        int active_batch_width) const noexcept;
    double record_ar_batch_sample_width_locked(double batch_dt_ms, int batch_width) noexcept;

    mutable std::mutex mu_;
    int num_layers_ = 28;
    double tpot_slo_ms_ = 101.4;
    double guard_ms_ = 12.0;
    double ema_layer_ms_ = 10.5;
    double ema_ar_base_ms_ = 51.0;
    double ema_ar_per_extra_ms_ = 3.5;
    int max_microbatch_cap_ = 8;
};

}  // namespace morphserve::control
