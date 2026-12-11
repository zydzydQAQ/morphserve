// Copyright 2026 Crossfade Authors.
// Pure binary C ABI for `libcrossfade_control.so` (zero JSON, zero exceptions,
// zero CUDA/OS dependencies).

#ifndef CROSSFADE_CONTROL_CONTROL_C_API_H_
#define CROSSFADE_CONTROL_CONTROL_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CfControlStatus {
  CF_CTRL_OK = 0,
  CF_CTRL_ERR_RUNTIME = 1,
  CF_CTRL_ERR_INVALID_ARG = 3,
} CfControlStatus;

typedef struct CfTopologyC {
  int num_gpus;
  int gpus_per_node;
  double intra_half_bw_gbps;
  double inter_socket_bw_gbps;
  double inter_node_bw_gbps;
  double solo_h2d_gbps;
  double agg_h2d_gbps;
  double intra_node_handoff_ms;
  double inter_node_handoff_ms;
  double intra_half_cap_gbps;    // <= 0 defaults to intra_half_bw_gbps
  double inter_socket_cap_gbps;  // <= 0 defaults to inter_socket_bw_gbps
  double inter_node_cap_gbps;    // <= 0 defaults to inter_node_bw_gbps
} CfTopologyC;

typedef struct CfRouterConfigC {
  int routing_mode;  // 0=dual_path, 1=local_only, 2=static_fission, 3=twostage_shm
  int use_h2d_pacer;
  int max_concurrent_h2d_per_half;
  int allow_cross_half_ship;
  int allow_inter_node_ship;
  double state_handoff_ms_override;  // < 0 uses topology handoff_ms
} CfRouterConfigC;

typedef struct CfWorkerStateC {
  int gpu_id;
  int role;  // 0=hybrid, 1=und, 2=gen
  double expert_alpha;
  double queue_wait_ms;
  int64_t kv_free_bytes;
  int post_evict;
  int colocated_ar_b;
} CfWorkerStateC;

typedef struct CfRouteRequestC {
  int src_gpu;
  int arch;          // 0=tight_mot, 1=bridge_mllm_dit
  int model_family;  // 0=bagel, 1=internvl_u, 2=synthetic
  int64_t kv_bytes;
  int64_t bridge_bytes;
  int64_t gen_expert_bytes;
  double dit_step1_ms;
  int dit_total_steps;
  int num_layers;
  int resolution;
  double est_dit_ms;
  double now_ms;
  double src_hold_credit_ms;
  int src_lock_held;
} CfRouteRequestC;

typedef struct CfRouteDecisionC {
  int path;       // 0=in_place_morph, 1=state_ship
  int ship_mode;  // 0=none, 1=nccl_dual, 2=nccl_static, 3=shm_static
  int src_gpu;
  int dst_gpu;
  double t_ship_ms;
  double t_morph_ms;
  double chosen_cost_ms;
  double selected_bw_gbps;
  int hop_tier;  // 0=self, 1=intra_half, 2=inter_socket, 3=inter_node
  int64_t reserved_kv_bytes;
} CfRouteDecisionC;

typedef struct CfWorkStealCandC {
  uint64_t waiter_id;
  int src_gpu;
  int origin_gpu;
  double wait_ahead_ms;
  int64_t est_mem_bytes;
  int64_t state_bytes;
  int64_t gen_expert_bytes;
  double dit_step1_ms;
  int num_layers;
  int resolution;
  int arch;
  int model_family;
} CfWorkStealCandC;

typedef struct CfQueueWaiterC {
  uint64_t waiter_id;
  double enqueue_ms;
  int64_t est_mem_bytes;
  double est_exec_ms;
  double slo_deadline_ms;
  int op_priority;
  int session_slo_intact;
  int completed_turns;
} CfQueueWaiterC;

typedef struct CfQueueSelectionC {
  uint64_t waiter_id;
  size_t chosen_index;
  int reordered;
  int memory_bypass;
  int starvation_promoted;
} CfQueueSelectionC;

typedef struct CfQueueStatsC {
  uint64_t dispatches_total;
  uint64_t reorders_total;
  uint64_t memory_bypasses_total;
  uint64_t starvation_promotions_total;
} CfQueueStatsC;

typedef struct cf_router_handle cf_router_t;
typedef struct cf_queue_handle cf_queue_t;
typedef struct cf_edf_handle cf_edf_t;

// --- ClusterRouter C ABI ---
cf_router_t* cf_router_create(const CfTopologyC* topo,
                              const CfRouterConfigC* cfg);
void cf_router_destroy(cf_router_t* r);

int cf_router_init_workers(cf_router_t* r, size_t num_gpus, const int* roles,
                           const double* initial_alphas,
                           const int64_t* kv_free_bytes);
int cf_router_get_worker(const cf_router_t* r, int gpu_id, CfWorkerStateC* out);
int cf_router_update_worker(cf_router_t* r, int gpu_id, int has_alpha,
                            double expert_alpha, int has_kv,
                            int64_t kv_free_bytes, int has_seq,
                            int64_t telemetry_seq);
void cf_router_set_colocated_ar(cf_router_t* r, int gpu_id, int count);
void cf_router_set_active_dit(cf_router_t* r, int gpu_id, int resolution,
                              double remaining_ms);
void cf_router_begin_p2p(cf_router_t* r, int src_gpu, int dst_gpu);
void cf_router_end_p2p(cf_router_t* r, int src_gpu, int dst_gpu);
void cf_router_begin_h2d(cf_router_t* r, int gpu_id);
void cf_router_end_h2d(cf_router_t* r, int gpu_id);
void cf_router_record_map(cf_router_t* r, double map_ms, double missing_frac);
double cf_router_estimated_full_map_ms(const cf_router_t* r);
void cf_router_set_ar_tdm(cf_router_t* r, double ar_a_ms, double ar_b_ms,
                          double tpot_slo_ms);

int cf_router_select_initial_gpu(
    cf_router_t* r, int modality, int arch, int preemptive,
    int max_preemptions_per_gpu, int64_t min_kv_bytes, size_t n_gpus,
    const int* gpu_busy, const int* active_dit_ranks,
    const int* active_preemptions, const int* active_dit_height,
    const double* feasible_queue_wait_ms);
int cf_router_select_oom_retry(const cf_router_t* r, int failed_gpu,
                               int64_t min_kv_bytes, size_t n_gpus,
                               const int* gpu_busy);
int cf_router_plan_transition(cf_router_t* r, const CfRouteRequestC* req,
                              size_t n_gpus, const int* gpu_busy,
                              const double* feasible_queue_wait_ms,
                              CfRouteDecisionC* out);
int cf_router_select_work_steal(const cf_router_t* r, int idle_gpu,
                                double now_ms, const CfWorkStealCandC* cands,
                                size_t n_cands);

void cf_router_reserve_queue(cf_router_t* r, int gpu_id, double delta_ms);
void cf_router_release_queue(cf_router_t* r, int gpu_id, double delta_ms);
void cf_router_reserve_kv(cf_router_t* r, int gpu_id, int64_t bytes);
void cf_router_release_kv(cf_router_t* r, int gpu_id, int64_t bytes,
                          int has_latest, int64_t latest_kv_free_bytes,
                          int has_seq, int64_t telemetry_seq);
void cf_router_reassign_dit(cf_router_t* r, int old_gpu, int new_gpu,
                            double est_dit_ms, int64_t kv_bytes_to_move,
                            int release_kv_on_new);

// --- GpuWaitQueue C ABI ---
cf_queue_t* cf_queue_create(int mode);
void cf_queue_destroy(cf_queue_t* q);
int cf_queue_select_and_pop(cf_queue_t* q, const CfQueueWaiterC* waiters,
                            size_t count, double now_ms,
                            int64_t live_free_mem_bytes,
                            CfQueueSelectionC* out_sel);
void cf_queue_get_stats(const cf_queue_t* q, CfQueueStatsC* out_stats);
void cf_queue_reset_stats(cf_queue_t* q);

// --- EdfScheduler C ABI ---
typedef struct CfEdfDiagnosticsC {
  double seg_c_ms_per_tok[3];
  double seg_sigma_ms[3];
  int seg_init[3];
  double ar_a_ms;
  double ar_b_ms;
  double ar_sigma_ms;
  int ar_a_init;
  int ar_b_init;
  double pre_c_ms_per_tok;
  double pre_sigma_ms;
  int pre_init;
  double guard_layer_ms;
  double guard_attn_ms;
  double guard_mlp_ms;
  double guard_prefill_ms;
} CfEdfDiagnosticsC;

cf_edf_t* cf_edf_create(int num_layers, double tpot_slo_ms, int hard_batch_cap);
void cf_edf_destroy(cf_edf_t* e);
double cf_edf_record_segment(cf_edf_t* e, int seg_kind, double dt_ms,
                             int n_tokens);
double cf_edf_predicted_segment_ms(const cf_edf_t* e, int seg_kind,
                                   int n_tokens);
double cf_edf_record_ar_batch(cf_edf_t* e, double batch_dt_ms, int batch_width);
double cf_edf_predicted_ar_step_ms(const cf_edf_t* e, int batch_width);
double cf_edf_record_prefill(cf_edf_t* e, double dt_ms, int n_in_tokens);
double cf_edf_predicted_prefill_ms(const cf_edf_t* e, int n_in_tokens);
double cf_edf_guard_ms(const cf_edf_t* e, int seg_kind);
double cf_edf_prefill_guard_ms(const cf_edf_t* e);
int cf_edf_analytical_max_batch(const cf_edf_t* e, double override_tpot_slo_ms,
                                int hbm_batch_cap);
int cf_edf_should_yield(const cf_edf_t* e, double now_s,
                        double earliest_deadline_s, int next_seg_kind,
                        int n_tokens, int active_batch_width);
int cf_edf_should_yield_prefill(const cf_edf_t* e, double now_s,
                                double prefill_deadline_s, int next_seg_kind,
                                int seg_n_tokens, int prefill_n_in_tokens);
int cf_edf_select_microbatch(const cf_edf_t* e, double now_s,
                             const double* deadlines_s,
                             const double* tpot_slos_ms, size_t num_tasks,
                             int hbm_batch_cap, size_t* out_due_indices,
                             size_t* out_due_count,
                             size_t* out_deferred_indices,
                             size_t* out_deferred_count);
int cf_edf_should_admit_prefill(const cf_edf_t* e, double now_s,
                                double prefill_deadline_s, int n_in_tokens,
                                double earliest_decode_deadline_s,
                                int live_decode_count);
void cf_edf_get_diagnostics(const cf_edf_t* e, CfEdfDiagnosticsC* out_diag);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // CROSSFADE_CONTROL_CONTROL_C_API_H_
