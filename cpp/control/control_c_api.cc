// Copyright 2026 Crossfade Authors.

#include "control_c_api.h"

#include "cluster_router.h"
#include "edf_scheduler.h"
#include "gpu_wait_queue.h"
#include "topology_atlas.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

struct cf_router_handle {
  std::unique_ptr<crossfade::control::ClusterRouter> impl;
};

struct cf_queue_handle {
  std::unique_ptr<crossfade::control::GpuWaitQueue> impl;
};

struct cf_edf_handle {
  std::unique_ptr<crossfade::control::EdfScheduler> impl;
};

namespace {

using namespace crossfade::control;

template <typename T>
std::vector<T> CopyArray(const T* ptr, size_t n) {
  if (!ptr || n == 0) return {};
  return std::vector<T>(ptr, ptr + n);
}

}  // namespace

extern "C" {

cf_router_t* cf_router_create(const CfTopologyC* topo,
                              const CfRouterConfigC* cfg,
                              const CfAtlasMorphC* morph_pts, size_t n_morph,
                              const CfAtlasColocC* coloc_pts, size_t n_coloc) {
  try {
    ClusterTopology t =
        topo ? ClusterTopology::FromMeasurements(
                   topo->num_gpus, topo->gpus_per_node, topo->intra_half_bw_gbps,
                   topo->inter_socket_bw_gbps, topo->inter_node_bw_gbps,
                   topo->solo_h2d_gbps, topo->agg_h2d_gbps,
                   topo->intra_node_handoff_ms, topo->inter_node_handoff_ms)
             : ClusterTopology::A100Pcie8GpuDefault();

    PerformanceAtlas atlas = PerformanceAtlas::A100Default();
    if (morph_pts && n_morph > 0) {
      std::vector<MorphAnchor> ma;
      ma.reserve(n_morph);
      for (size_t i = 0; i < n_morph; ++i) {
        ma.push_back(MorphAnchor{static_cast<ModelFamily>(morph_pts[i].model_family),
                                 morph_pts[i].resolution, morph_pts[i].alpha_g,
                                 morph_pts[i].is_post_evict != 0,
                                 morph_pts[i].raw_h2d_ms,
                                 morph_pts[i].exposed_stall_ms,
                                 morph_pts[i].map_ms});
      }
      atlas.ReplaceMorphAnchors(std::move(ma));
    }
    if (coloc_pts && n_coloc > 0) {
      std::vector<ColocStretchAnchor> ca;
      ca.reserve(n_coloc);
      for (size_t i = 0; i < n_coloc; ++i) {
        ca.push_back(ColocStretchAnchor{
            static_cast<ModelFamily>(coloc_pts[i].model_family),
            coloc_pts[i].resolution, coloc_pts[i].colocated_ar_b,
            coloc_pts[i].step_stretch_factor});
      }
      atlas.ReplaceColocAnchors(std::move(ca));
    }

    RouterConfig rc;
    if (cfg) {
      rc.routing_mode = static_cast<RoutingMode>(cfg->routing_mode);
      rc.use_atlas_3d = cfg->use_atlas_3d != 0;
      rc.use_h2d_pacer = cfg->use_h2d_pacer != 0;
      rc.max_concurrent_h2d_per_half = std::max(1, cfg->max_concurrent_h2d_per_half);
      rc.map_overhead_ms_full = cfg->map_overhead_ms_full;
      rc.overlap_efficiency = cfg->overlap_efficiency;
      rc.allow_cross_half_ship = cfg->allow_cross_half_ship != 0;
      rc.allow_inter_node_ship = cfg->allow_inter_node_ship != 0;
      rc.max_inter_node_state_bytes = cfg->max_inter_node_state_bytes;
      rc.work_steal_hysteresis_ms = cfg->work_steal_hysteresis_ms;
      if (cfg->state_handoff_ms_override >= 0.0) {
        rc.state_handoff_ms_override = cfg->state_handoff_ms_override;
      }
    }
    return new cf_router_handle{
        std::make_unique<ClusterRouter>(std::move(t), std::move(atlas), rc)};
  } catch (...) {
    return nullptr;
  }
}

void cf_router_destroy(cf_router_t* r) {
  try {
    delete r;
  } catch (...) {
  }
}

int cf_router_init_workers(cf_router_t* r, size_t num_gpus, const int* roles,
                           const double* initial_alphas,
                           const int64_t* kv_free_bytes) {
  if (!r || !r->impl) return CF_CTRL_ERR_INVALID_ARG;
  try {
    std::vector<WorkerRole> vr(num_gpus, WorkerRole::kHybrid);
    for (size_t i = 0; i < num_gpus && roles; ++i) {
      vr[i] = static_cast<WorkerRole>(roles[i]);
    }
    r->impl->InitWorkers(vr, CopyArray(initial_alphas, num_gpus),
                         CopyArray(kv_free_bytes, num_gpus));
    return CF_CTRL_OK;
  } catch (...) {
    return CF_CTRL_ERR_RUNTIME;
  }
}

int cf_router_get_worker(const cf_router_t* r, int gpu_id, CfWorkerStateC* out) {
  if (!r || !r->impl || !out) return CF_CTRL_ERR_INVALID_ARG;
  try {
    WorkerState ws;
    if (!r->impl->GetWorkerState(gpu_id, &ws)) return CF_CTRL_ERR_INVALID_ARG;
    out->gpu_id = ws.gpu_id;
    out->role = static_cast<int>(ws.role);
    out->expert_alpha = ws.expert_alpha;
    out->queue_wait_ms = ws.queue_wait_ms;
    out->active_h2d_transfers = ws.active_h2d_transfers;
    out->kv_free_bytes = ws.kv_free_bytes;
    out->p2p_concurrent_links = ws.p2p_concurrent_links;
    out->post_evict = ws.post_evict ? 1 : 0;
    out->colocated_ar_b = ws.colocated_ar_b;
    return CF_CTRL_OK;
  } catch (...) {
    return CF_CTRL_ERR_RUNTIME;
  }
}

int cf_router_update_worker(cf_router_t* r, int gpu_id, int has_alpha,
                            double expert_alpha, int has_kv,
                            int64_t kv_free_bytes, int has_seq,
                            int64_t telemetry_seq) {
  if (!r || !r->impl) return CF_CTRL_ERR_INVALID_ARG;
  try {
    r->impl->UpdateTelemetry(
        gpu_id,
        has_alpha ? std::optional<double>(expert_alpha) : std::nullopt,
        has_kv ? std::optional<int64_t>(kv_free_bytes) : std::nullopt,
        has_seq ? std::optional<int64_t>(telemetry_seq) : std::nullopt);
    return CF_CTRL_OK;
  } catch (...) {
    return CF_CTRL_ERR_RUNTIME;
  }
}

void cf_router_set_colocated_ar(cf_router_t* r, int gpu_id, int count) {
  try {
    if (r && r->impl) r->impl->SetColocatedArCount(gpu_id, count);
  } catch (...) {
  }
}

void cf_router_set_active_dit(cf_router_t* r, int gpu_id, int resolution,
                              double remaining_ms) {
  try {
    if (r && r->impl) r->impl->SetActiveDit(gpu_id, resolution, remaining_ms);
  } catch (...) {
  }
}

void cf_router_observe_dit(cf_router_t* r, uint64_t session_key, int is_edit) {
  try {
    if (r && r->impl) r->impl->ObserveDitTurn(session_key, is_edit != 0);
  } catch (...) {
  }
}

void cf_router_observe_session_end(cf_router_t* r, uint64_t session_key) {
  try {
    if (r && r->impl) r->impl->ObserveSessionEnd(session_key);
  } catch (...) {
  }
}

int cf_router_select_initial_gpu(
    cf_router_t* r, int modality, int arch, int preemptive,
    int max_preemptions_per_gpu, size_t n_gpus, const int* gpu_busy,
    const int* active_dit_ranks, const int* active_preemptions,
    const int* active_dit_height, const double* feasible_queue_wait_ms) {
  if (!r || !r->impl) return -1;
  try {
    InitialPlaceRequest req;
    req.modality = static_cast<ModalityPlan>(modality);
    req.arch = static_cast<CptgArch>(arch);
    req.preemptive = preemptive != 0;
    req.max_preemptions_per_gpu = max_preemptions_per_gpu;
    req.gpu_busy = CopyArray(gpu_busy, n_gpus);
    req.active_dit_ranks = CopyArray(active_dit_ranks, n_gpus);
    req.active_preemptions = CopyArray(active_preemptions, n_gpus);
    req.active_dit_height = CopyArray(active_dit_height, n_gpus);
    req.feasible_queue_wait_ms = CopyArray(feasible_queue_wait_ms, n_gpus);
    return r->impl->SelectInitialGpu(req);
  } catch (...) {
    return -1;
  }
}

int cf_router_select_oom_retry(const cf_router_t* r, int failed_gpu,
                               size_t n_gpus, const int* gpu_busy) {
  if (!r || !r->impl) return failed_gpu;
  try {
    return r->impl->SelectOomRetryGpu(failed_gpu, CopyArray(gpu_busy, n_gpus));
  } catch (...) {
    return failed_gpu;
  }
}

int cf_router_plan_transition(cf_router_t* r, const CfRouteRequestC* req,
                              size_t n_gpus, const int* gpu_busy,
                              const double* feasible_queue_wait_ms,
                              CfRouteDecisionC* out) {
  if (!r || !r->impl || !req || !out) return CF_CTRL_ERR_INVALID_ARG;
  try {
    TransitionRequest tr;
    tr.src_gpu = req->src_gpu;
    tr.arch = static_cast<CptgArch>(req->arch);
    tr.model_family = static_cast<ModelFamily>(req->model_family);
    tr.kv_bytes = req->kv_bytes;
    tr.bridge_bytes = req->bridge_bytes;
    tr.gen_expert_bytes = req->gen_expert_bytes;
    tr.dit_step1_ms = req->dit_step1_ms;
    tr.dit_total_steps = req->dit_total_steps;
    tr.resolution = req->resolution;
    tr.est_dit_ms = req->est_dit_ms;
    tr.now_ms = req->now_ms;
    tr.src_hold_credit_ms = req->src_hold_credit_ms;
    tr.src_lock_held = req->src_lock_held != 0;
    tr.gpu_busy = CopyArray(gpu_busy, n_gpus);
    tr.feasible_queue_wait_ms = CopyArray(feasible_queue_wait_ms, n_gpus);

    RouteDecision dec;
    if (!r->impl->PlanTransition(tr, &dec)) return CF_CTRL_ERR_INVALID_ARG;
    out->path = static_cast<int>(dec.path);
    out->ship_mode = static_cast<int>(dec.ship_mode);
    out->src_gpu = dec.src_gpu;
    out->dst_gpu = dec.dst_gpu;
    out->t_ship_ms = dec.t_ship_ms;
    out->t_morph_ms = dec.t_morph_ms;
    out->chosen_cost_ms = dec.chosen_cost_ms;
    out->selected_bw_gbps = dec.selected_bw_gbps;
    out->hop_tier = static_cast<int>(dec.hop_tier);
    out->reserved_kv_bytes = dec.reserved_kv_bytes;
    out->roundtrip_gamma = dec.roundtrip_gamma;
    return CF_CTRL_OK;
  } catch (...) {
    return CF_CTRL_ERR_RUNTIME;
  }
}

int cf_router_select_work_steal(const cf_router_t* r, int idle_gpu,
                                double now_ms, const CfWorkStealCandC* cands,
                                size_t n_cands) {
  if (!r || !r->impl || !cands || n_cands == 0) return -1;
  try {
    std::vector<WorkStealCandidate> v;
    v.reserve(n_cands);
    for (size_t i = 0; i < n_cands; ++i) {
      v.push_back(WorkStealCandidate{
          cands[i].waiter_id, cands[i].src_gpu, cands[i].origin_gpu,
          cands[i].wait_ahead_ms, cands[i].est_mem_bytes, cands[i].state_bytes,
          cands[i].gen_expert_bytes, cands[i].dit_step1_ms, cands[i].resolution,
          static_cast<CptgArch>(cands[i].arch),
          static_cast<ModelFamily>(cands[i].model_family),
          cands[i].session_slo_intact != 0, cands[i].completed_turns,
          cands[i].sunk_compute_ms});
    }
    return r->impl->SelectWorkSteal(idle_gpu, now_ms, v);
  } catch (...) {
    return -1;
  }
}

void cf_router_reserve_queue(cf_router_t* r, int gpu_id, double delta_ms) {
  try {
    if (r && r->impl) r->impl->ReserveQueue(gpu_id, delta_ms);
  } catch (...) {
  }
}

void cf_router_release_queue(cf_router_t* r, int gpu_id, double delta_ms) {
  try {
    if (r && r->impl) r->impl->ReleaseQueue(gpu_id, delta_ms);
  } catch (...) {
  }
}

void cf_router_reserve_kv(cf_router_t* r, int gpu_id, int64_t bytes) {
  try {
    if (r && r->impl) r->impl->ReserveKv(gpu_id, bytes);
  } catch (...) {
  }
}

void cf_router_release_kv(cf_router_t* r, int gpu_id, int64_t bytes,
                          int has_latest, int64_t latest_kv_free_bytes,
                          int has_seq, int64_t telemetry_seq) {
  try {
    if (!r || !r->impl) return;
    r->impl->ReleaseKv(
        gpu_id, bytes,
        has_latest ? std::optional<int64_t>(latest_kv_free_bytes) : std::nullopt,
        has_seq ? std::optional<int64_t>(telemetry_seq) : std::nullopt);
  } catch (...) {
  }
}

void cf_router_reassign_dit(cf_router_t* r, int old_gpu, int new_gpu,
                            double est_dit_ms, int64_t kv_bytes_to_move,
                            int release_kv_on_new) {
  try {
    if (r && r->impl) {
      r->impl->ReassignDitReservation(old_gpu, new_gpu, est_dit_ms,
                                      kv_bytes_to_move, release_kv_on_new != 0);
    }
  } catch (...) {
  }
}

// --- GpuWaitQueue C ABI ---

cf_queue_t* cf_queue_create(int mode, double max_wait_aging_ms,
                            int max_bypasses) {
  try {
    QueuePolicy p{static_cast<QueueMode>(mode), max_wait_aging_ms, max_bypasses};
    return new cf_queue_handle{std::make_unique<GpuWaitQueue>(p)};
  } catch (...) {
    return nullptr;
  }
}

void cf_queue_destroy(cf_queue_t* q) {
  try {
    delete q;
  } catch (...) {
  }
}

int cf_queue_select_and_pop(cf_queue_t* q, CfQueueWaiterC* waiters,
                            size_t count, double now_ms,
                            int64_t live_free_mem_bytes,
                            CfQueueSelectionC* out_sel) {
  if (!q || !q->impl || !waiters || count == 0 || !out_sel) {
    return CF_CTRL_ERR_INVALID_ARG;
  }
  try {
    std::vector<QueueWaiter> v;
    v.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      v.push_back(QueueWaiter{
          waiters[i].waiter_id, waiters[i].enqueue_ms, waiters[i].est_mem_bytes,
          waiters[i].est_exec_ms, waiters[i].slo_deadline_ms,
          waiters[i].op_priority, waiters[i].bypass_count,
          waiters[i].session_slo_intact != 0, waiters[i].completed_turns});
    }
    auto sel = q->impl->SelectAndPop(v, now_ms, live_free_mem_bytes);
    if (!sel.has_value()) return CF_CTRL_ERR_RUNTIME;

    // Write updated bypass counts back into the remaining slots of `waiters`.
    for (const auto& rem : v) {
      for (size_t i = 0; i < count; ++i) {
        if (waiters[i].waiter_id == rem.waiter_id) {
          waiters[i].bypass_count = rem.bypass_count;
          break;
        }
      }
    }
    out_sel->waiter_id = sel->waiter_id;
    out_sel->chosen_index = sel->chosen_index;
    out_sel->reordered = sel->reordered ? 1 : 0;
    out_sel->memory_bypass = sel->memory_bypass ? 1 : 0;
    out_sel->starvation_promoted = sel->starvation_promoted ? 1 : 0;
    return CF_CTRL_OK;
  } catch (...) {
    return CF_CTRL_ERR_RUNTIME;
  }
}

void cf_queue_get_stats(const cf_queue_t* q, CfQueueStatsC* out_stats) {
  try {
    if (!q || !q->impl || !out_stats) return;
    const QueueStats s = q->impl->Stats();
    out_stats->dispatches_total = s.dispatches_total;
    out_stats->reorders_total = s.reorders_total;
    out_stats->memory_bypasses_total = s.memory_bypasses_total;
    out_stats->starvation_promotions_total = s.starvation_promotions_total;
  } catch (...) {
  }
}

void cf_queue_reset_stats(cf_queue_t* q) {
  try {
    if (q && q->impl) q->impl->ResetStats();
  } catch (...) {
  }
}

// --- EdfScheduler C ABI ---

cf_edf_t* cf_edf_create(int num_layers, double tpot_slo_ms, double guard_ms,
                        double init_layer_ms, double init_ar_step_ms,
                        int max_microbatch_cap) {
  try {
    EdfConfig cfg{num_layers, tpot_slo_ms, guard_ms,
                  init_layer_ms, init_ar_step_ms, max_microbatch_cap};
    return new cf_edf_handle{std::make_unique<EdfScheduler>(cfg)};
  } catch (...) {
    return nullptr;
  }
}

void cf_edf_destroy(cf_edf_t* e) {
  try {
    delete e;
  } catch (...) {
  }
}

void cf_edf_set_state(cf_edf_t* e, double tpot_slo_ms, double guard_ms,
                      double ema_layer_ms, double ema_ar_step_ms,
                      int max_microbatch_cap) {
  try {
    if (e && e->impl) {
      e->impl->SetState(tpot_slo_ms, guard_ms, ema_layer_ms, ema_ar_step_ms,
                        max_microbatch_cap);
    }
  } catch (...) {
  }
}

void cf_edf_get_emas(const cf_edf_t* e, double* out_ema_layer_ms,
                     double* out_ema_ar_step_ms) {
  try {
    if (e && e->impl) e->impl->GetEmas(out_ema_layer_ms, out_ema_ar_step_ms);
  } catch (...) {
  }
}

int cf_edf_adaptive_chunk_layers(const cf_edf_t* e, double override_tpot_slo_ms,
                                 int active_batch_width) {
  try {
    return (e && e->impl)
               ? e->impl->AdaptiveChunkLayers(override_tpot_slo_ms,
                                              active_batch_width)
               : 1;
  } catch (...) {
    return 1;
  }
}

double cf_edf_record_layer(cf_edf_t* e, double layer_dt_ms) {
  try {
    return (e && e->impl) ? e->impl->RecordLayerSample(layer_dt_ms) : 0.0;
  } catch (...) {
    return 0.0;
  }
}

double cf_edf_record_ar_batch(cf_edf_t* e, double batch_dt_ms, int batch_width) {
  try {
    return (e && e->impl) ? e->impl->RecordArBatchSample(batch_dt_ms, batch_width)
                          : 0.0;
  } catch (...) {
    return 0.0;
  }
}

double cf_edf_predicted_ar_step_ms(const cf_edf_t* e, int batch_width) {
  try {
    return (e && e->impl) ? e->impl->PredictedArStepMs(batch_width) : 0.0;
  } catch (...) {
    return 0.0;
  }
}

int cf_edf_should_yield(const cf_edf_t* e, double now_s,
                        double earliest_deadline_s, double next_unit_ms,
                        int active_batch_width) {
  try {
    return (e && e->impl &&
            e->impl->ShouldYield(now_s, earliest_deadline_s, next_unit_ms,
                                 active_batch_width))
               ? 1
               : 0;
  } catch (...) {
    return 0;
  }
}

int cf_edf_select_microbatch(const cf_edf_t* e, double now_s,
                             const double* deadlines_s, size_t num_tasks,
                             int force_all_urgent, size_t* out_due_indices,
                             size_t* out_due_count,
                             size_t* out_deferred_indices,
                             size_t* out_deferred_count) {
  if (!e || !e->impl || !out_due_count || !out_deferred_count) {
    return CF_CTRL_ERR_INVALID_ARG;
  }
  try {
    std::vector<size_t> due;
    std::vector<size_t> def;
    e->impl->SelectMicrobatch(now_s, deadlines_s, num_tasks,
                              force_all_urgent != 0, &due, &def);
    *out_due_count = due.size();
    *out_deferred_count = def.size();
    if (out_due_indices) {
      for (size_t i = 0; i < due.size(); ++i) out_due_indices[i] = due[i];
    }
    if (out_deferred_indices) {
      for (size_t i = 0; i < def.size(); ++i) out_deferred_indices[i] = def[i];
    }
    return CF_CTRL_OK;
  } catch (...) {
    return CF_CTRL_ERR_RUNTIME;
  }
}

}  // extern "C"
