// Copyright 2026 Crossfade Authors.
// pybind11 bindings for the C++17 Control Plane (`crossfade._control`).
// Strictly zero CUDA / VMM / libdl dependencies.

#include "crossfade/control/cluster_router.h"
#include "crossfade/control/edf_scheduler.h"
#include "crossfade/control/gpu_wait_queue.h"
#include "crossfade/control/topology_atlas.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace crossfade::control;

PYBIND11_MODULE(_control, m) {
  m.doc() = "Crossfade C++17 Control Plane (ClusterRouter, GpuWaitQueue, EdfScheduler)";

  py::enum_<FabricTier>(m, "FabricTier")
      .value("SELF", FabricTier::kSelf)
      .value("INTRA_HALF", FabricTier::kIntraHalf)
      .value("INTER_SOCKET", FabricTier::kInterSocket)
      .value("INTER_NODE", FabricTier::kInterNode);

  py::enum_<ModelFamily>(m, "ModelFamily")
      .value("BAGEL", ModelFamily::kBagel)
      .value("INTERNVL_U", ModelFamily::kInternVlU)
      .value("SYNTHETIC", ModelFamily::kSynthetic);

  py::enum_<CptgArch>(m, "CptgArch")
      .value("TIGHT_MOT", CptgArch::kTightMot)
      .value("BRIDGE_MLLM_DIT", CptgArch::kBridgeMllmDit);

  py::enum_<RoutingMode>(m, "RoutingMode")
      .value("DUAL_PATH", RoutingMode::kDualPath)
      .value("LOCAL_ONLY", RoutingMode::kLocalOnly);

  py::enum_<RoutePath>(m, "RoutePath")
      .value("IN_PLACE_MORPH", RoutePath::kInPlaceMorph)
      .value("STATE_SHIP", RoutePath::kStateShip);

  py::enum_<ShipMode>(m, "ShipMode")
      .value("NONE", ShipMode::kNone)
      .value("NCCL_DUAL", ShipMode::kNcclDual);

  py::enum_<ModalityPlan>(m, "ModalityPlan")
      .value("AR_ONLY", ModalityPlan::kArOnly)
      .value("COT_THEN_DIT", ModalityPlan::kCotThenDit)
      .value("DIT_T2I", ModalityPlan::kDitT2i)
      .value("DIT_EDIT", ModalityPlan::kDitEdit);

  py::enum_<QueueMode>(m, "QueueMode")
      .value("MEMORY_SLACK", QueueMode::kMemorySlack)
      .value("FCFS", QueueMode::kFcfs);

  py::enum_<SegmentKind>(m, "SegmentKind")
      .value("LAYER", SegmentKind::kLayer)
      .value("ATTN", SegmentKind::kAttn)
      .value("MLP", SegmentKind::kMlp);

  // --- Topology & Analytical Performance Model ---

  py::class_<PcieHalfGroup>(m, "PcieHalfGroup")
      .def(py::init<>())
      .def_readwrite("group_id", &PcieHalfGroup::group_id)
      .def_readwrite("numa_node", &PcieHalfGroup::numa_node)
      .def_readwrite("gpu_ids", &PcieHalfGroup::gpu_ids)
      .def_readwrite("aggregate_h2d_gbps", &PcieHalfGroup::aggregate_h2d_gbps)
      .def_readwrite("solo_h2d_gbps", &PcieHalfGroup::solo_h2d_gbps);

  py::class_<ClusterTopology>(m, "ClusterTopology")
      .def(py::init<>())
      .def_readwrite("num_gpus", &ClusterTopology::num_gpus)
      .def_readwrite("gpus_per_node", &ClusterTopology::gpus_per_node)
      .def_readwrite("half_groups", &ClusterTopology::half_groups)
      .def_readwrite("intra_half_p2p_cap_gbps", &ClusterTopology::intra_half_p2p_cap_gbps)
      .def_readwrite("cross_half_p2p_cap_gbps", &ClusterTopology::cross_half_p2p_cap_gbps)
      .def_readwrite("inter_node_p2p_cap_gbps", &ClusterTopology::inter_node_p2p_cap_gbps)
      .def_readwrite("intra_node_handoff_ms", &ClusterTopology::intra_node_handoff_ms)
      .def_readwrite("inter_node_handoff_ms", &ClusterTopology::inter_node_handoff_ms)
      .def_readwrite("p2p_bw_gbps", &ClusterTopology::p2p_bw_gbps)
      .def_static("a100_pcie_8gpu_default", &ClusterTopology::A100Pcie8GpuDefault)
      .def_static("from_measurements", &ClusterTopology::FromMeasurements,
                  py::arg("world_size"), py::arg("gpus_per_node"),
                  py::arg("intra_bw_gbps"), py::arg("socket_bw_gbps"),
                  py::arg("inter_bw_gbps"), py::arg("solo_h2d_gbps"),
                  py::arg("agg_h2d_gbps"), py::arg("intra_handoff_ms") = 3.0,
                  py::arg("inter_handoff_ms") = 8.0,
                  py::arg("intra_cap_gbps") = 0.0,
                  py::arg("socket_cap_gbps") = 0.0,
                  py::arg("inter_cap_gbps") = 0.0)
      .def("node_of", &ClusterTopology::NodeOf)
      .def("same_node", &ClusterTopology::SameNode)
      .def("half_group_id_of", &ClusterTopology::HalfGroupIdOf)
      .def("numa_node_of", &ClusterTopology::NumaNodeOf)
      .def("same_half", &ClusterTopology::SameHalf)
      .def("tier", &ClusterTopology::Tier)
      .def("handoff_ms", &ClusterTopology::HandoffMs)
      .def("solo_h2d_gbps", &ClusterTopology::SoloH2dGbps)
      .def("effective_h2d_gbps", &ClusterTopology::EffectiveH2dGbps)
      .def("effective_p2p_gbps", &ClusterTopology::EffectiveP2pGbps,
           py::arg("src_gpu"), py::arg("dst_gpu"),
           py::arg("concurrent_intra_half") = 1,
           py::arg("concurrent_cross_half") = 1,
           py::arg("concurrent_inter_node") = 1)
      .def("peer_candidates", &ClusterTopology::PeerCandidates,
           py::arg("src_gpu"), py::arg("prefer_same_half") = true)
      .def("gpu_to_group_map", &ClusterTopology::GpuToGroupMap);

  py::class_<MorphStallEstimate>(m, "MorphStallEstimate")
      .def_readonly("raw_h2d_ms", &MorphStallEstimate::raw_h2d_ms)
      .def_readonly("exposed_stall_ms", &MorphStallEstimate::exposed_stall_ms)
      .def_readonly("map_ms", &MorphStallEstimate::map_ms)
      .def_readonly("hidden_frac", &MorphStallEstimate::hidden_frac);

  py::class_<PerformanceAtlas>(m, "PerformanceAtlas")
      .def(py::init<>())
      .def_static("estimate_pipeline_analytical",
                  &PerformanceAtlas::EstimatePipelineAnalytical,
                  py::arg("alpha_g"), py::arg("is_post_evict"),
                  py::arg("gen_expert_bytes"), py::arg("bw_h2d_gbps"),
                  py::arg("dit_step1_ms"), py::arg("map_overhead_ms_full"),
                  py::arg("num_layers"))
      .def_static("dit_step_stretch_factor",
                  &PerformanceAtlas::DitStepStretchFactor,
                  py::arg("colocated_ar_b"), py::arg("ar_step_ms"),
                  py::arg("tpot_slo_ms"), py::arg("dit_layer_ms"));

  // --- ClusterRouter ---

  py::class_<RouterConfig>(m, "RouterConfig")
      .def(py::init([](RoutingMode routing_mode, bool use_h2d_pacer,
                       int max_concurrent_h2d_per_half,
                       bool allow_cross_half_ship, bool allow_inter_node_ship,
                       bool use_live_contention) {
             return RouterConfig{routing_mode,
                                 use_h2d_pacer,
                                 max_concurrent_h2d_per_half,
                                 allow_cross_half_ship,
                                 allow_inter_node_ship,
                                 use_live_contention};
           }),
           py::arg("routing_mode") = RoutingMode::kDualPath,
           py::arg("use_h2d_pacer") = true,
           py::arg("max_concurrent_h2d_per_half") = 1,
           py::arg("allow_cross_half_ship") = true,
           py::arg("allow_inter_node_ship") = true,
           py::arg("use_live_contention") = true)
      .def_readwrite("routing_mode", &RouterConfig::routing_mode)
      .def_readwrite("use_h2d_pacer", &RouterConfig::use_h2d_pacer)
      .def_readwrite("max_concurrent_h2d_per_half", &RouterConfig::max_concurrent_h2d_per_half)
      .def_readwrite("allow_cross_half_ship", &RouterConfig::allow_cross_half_ship)
      .def_readwrite("allow_inter_node_ship", &RouterConfig::allow_inter_node_ship)
      .def_readwrite("use_live_contention", &RouterConfig::use_live_contention);

  py::class_<WorkerState>(m, "WorkerState")
      .def(py::init<>())
      .def_readwrite("gpu_id", &WorkerState::gpu_id)
      .def_readwrite("expert_alpha", &WorkerState::expert_alpha)
      .def_readwrite("queue_wait_ms", &WorkerState::queue_wait_ms)
      .def_readwrite("kv_free_bytes", &WorkerState::kv_free_bytes)
      .def_readwrite("post_evict", &WorkerState::post_evict)
      .def_readwrite("colocated_ar_b", &WorkerState::colocated_ar_b)
      .def_readwrite("active_dit_resolution", &WorkerState::active_dit_resolution)
      .def_readwrite("active_dit_remaining_ms", &WorkerState::active_dit_remaining_ms);

  py::class_<InitialPlaceRequest>(m, "InitialPlaceRequest")
      .def(py::init([](ModalityPlan modality, CptgArch arch, bool preemptive,
                       int max_preemptions_per_gpu, int64_t min_kv_bytes,
                       std::vector<int> gpu_busy,
                       std::vector<int> active_dit_ranks,
                       std::vector<int> active_preemptions,
                       std::vector<int> active_dit_height,
                       std::vector<double> feasible_queue_wait_ms) {
             return InitialPlaceRequest{modality,
                                        arch,
                                        preemptive,
                                        max_preemptions_per_gpu,
                                        min_kv_bytes,
                                        std::move(gpu_busy),
                                        std::move(active_dit_ranks),
                                        std::move(active_preemptions),
                                        std::move(active_dit_height),
                                        std::move(feasible_queue_wait_ms)};
           }),
           py::arg("modality") = ModalityPlan::kArOnly,
           py::arg("arch") = CptgArch::kTightMot,
           py::arg("preemptive") = true,
           py::arg("max_preemptions_per_gpu") = 16,
           py::arg("min_kv_bytes") = 0,
           py::arg("gpu_busy") = std::vector<int>{},
           py::arg("active_dit_ranks") = std::vector<int>{},
           py::arg("active_preemptions") = std::vector<int>{},
           py::arg("active_dit_height") = std::vector<int>{},
           py::arg("feasible_queue_wait_ms") = std::vector<double>{})
      .def_readwrite("modality", &InitialPlaceRequest::modality)
      .def_readwrite("arch", &InitialPlaceRequest::arch)
      .def_readwrite("preemptive", &InitialPlaceRequest::preemptive)
      .def_readwrite("max_preemptions_per_gpu", &InitialPlaceRequest::max_preemptions_per_gpu)
      .def_readwrite("min_kv_bytes", &InitialPlaceRequest::min_kv_bytes)
      .def_readwrite("gpu_busy", &InitialPlaceRequest::gpu_busy)
      .def_readwrite("active_dit_ranks", &InitialPlaceRequest::active_dit_ranks)
      .def_readwrite("active_preemptions", &InitialPlaceRequest::active_preemptions)
      .def_readwrite("active_dit_height", &InitialPlaceRequest::active_dit_height)
      .def_readwrite("feasible_queue_wait_ms", &InitialPlaceRequest::feasible_queue_wait_ms);

  py::class_<TransitionRequest>(m, "TransitionRequest")
      .def(py::init([](int src_gpu, CptgArch arch, ModelFamily model_family,
                       int64_t kv_bytes, int64_t bridge_bytes,
                       int64_t gen_expert_bytes, double dit_step1_ms,
                       int dit_total_steps, int num_layers, int resolution,
                       double est_dit_ms, double now_ms,
                       std::vector<int> gpu_busy,
                       std::vector<double> feasible_queue_wait_ms) {
             return TransitionRequest{src_gpu,
                                      arch,
                                      model_family,
                                      kv_bytes,
                                      bridge_bytes,
                                      gen_expert_bytes,
                                      dit_step1_ms,
                                      dit_total_steps,
                                      num_layers,
                                      resolution,
                                      est_dit_ms,
                                      now_ms,
                                      std::move(gpu_busy),
                                      std::move(feasible_queue_wait_ms)};
           }),
           py::arg("src_gpu") = 0, py::arg("arch") = CptgArch::kTightMot,
           py::arg("model_family") = ModelFamily::kBagel,
           py::arg("kv_bytes") = 0, py::arg("bridge_bytes") = 0,
           py::arg("gen_expert_bytes") = 0, py::arg("dit_step1_ms") = 0.0,
           py::arg("dit_total_steps") = 1, py::arg("num_layers") = 1,
           py::arg("resolution") = 0, py::arg("est_dit_ms") = 0.0,
           py::arg("now_ms") = 0.0, py::arg("gpu_busy") = std::vector<int>{},
           py::arg("feasible_queue_wait_ms") = std::vector<double>{})
      .def_readwrite("src_gpu", &TransitionRequest::src_gpu)
      .def_readwrite("arch", &TransitionRequest::arch)
      .def_readwrite("model_family", &TransitionRequest::model_family)
      .def_readwrite("kv_bytes", &TransitionRequest::kv_bytes)
      .def_readwrite("bridge_bytes", &TransitionRequest::bridge_bytes)
      .def_readwrite("gen_expert_bytes", &TransitionRequest::gen_expert_bytes)
      .def_readwrite("dit_step1_ms", &TransitionRequest::dit_step1_ms)
      .def_readwrite("dit_total_steps", &TransitionRequest::dit_total_steps)
      .def_readwrite("num_layers", &TransitionRequest::num_layers)
      .def_readwrite("resolution", &TransitionRequest::resolution)
      .def_readwrite("est_dit_ms", &TransitionRequest::est_dit_ms)
      .def_readwrite("now_ms", &TransitionRequest::now_ms)
      .def_readwrite("gpu_busy", &TransitionRequest::gpu_busy)
      .def_readwrite("feasible_queue_wait_ms", &TransitionRequest::feasible_queue_wait_ms)
      .def("effective_state_bytes", &TransitionRequest::EffectiveStateBytes);

  py::class_<RouteDecision>(m, "RouteDecision")
      .def_readonly("path", &RouteDecision::path)
      .def_readonly("ship_mode", &RouteDecision::ship_mode)
      .def_readonly("src_gpu", &RouteDecision::src_gpu)
      .def_readonly("dst_gpu", &RouteDecision::dst_gpu)
      .def_readonly("t_ship_ms", &RouteDecision::t_ship_ms)
      .def_readonly("t_morph_ms", &RouteDecision::t_morph_ms)
      .def_readonly("chosen_cost_ms", &RouteDecision::chosen_cost_ms)
      .def_readonly("selected_bw_gbps", &RouteDecision::selected_bw_gbps)
      .def_readonly("hop_tier", &RouteDecision::hop_tier)
      .def_readonly("reserved_kv_bytes", &RouteDecision::reserved_kv_bytes);

  py::class_<WorkStealCandidate>(m, "WorkStealCandidate")
      .def(py::init([](uint64_t waiter_id, int src_gpu, int origin_gpu,
                       double wait_ahead_ms, int64_t est_mem_bytes,
                       int64_t state_bytes, int64_t gen_expert_bytes,
                       double dit_step1_ms, int num_layers, int resolution,
                       CptgArch arch, ModelFamily model_family) {
             return WorkStealCandidate{waiter_id,       src_gpu,
                                       origin_gpu,      wait_ahead_ms,
                                       est_mem_bytes,   state_bytes,
                                       gen_expert_bytes, dit_step1_ms,
                                       num_layers,      resolution,
                                       arch,            model_family};
           }),
           py::arg("waiter_id") = 0, py::arg("src_gpu") = 0,
           py::arg("origin_gpu") = -1, py::arg("wait_ahead_ms") = 0.0,
           py::arg("est_mem_bytes") = 0, py::arg("state_bytes") = 0,
           py::arg("gen_expert_bytes") = 0, py::arg("dit_step1_ms") = 0.0,
           py::arg("num_layers") = 1, py::arg("resolution") = 0,
           py::arg("arch") = CptgArch::kTightMot,
           py::arg("model_family") = ModelFamily::kBagel)
      .def_readwrite("waiter_id", &WorkStealCandidate::waiter_id)
      .def_readwrite("src_gpu", &WorkStealCandidate::src_gpu)
      .def_readwrite("origin_gpu", &WorkStealCandidate::origin_gpu)
      .def_readwrite("wait_ahead_ms", &WorkStealCandidate::wait_ahead_ms)
      .def_readwrite("est_mem_bytes", &WorkStealCandidate::est_mem_bytes)
      .def_readwrite("state_bytes", &WorkStealCandidate::state_bytes)
      .def_readwrite("gen_expert_bytes", &WorkStealCandidate::gen_expert_bytes)
      .def_readwrite("dit_step1_ms", &WorkStealCandidate::dit_step1_ms)
      .def_readwrite("num_layers", &WorkStealCandidate::num_layers)
      .def_readwrite("resolution", &WorkStealCandidate::resolution)
      .def_readwrite("arch", &WorkStealCandidate::arch)
      .def_readwrite("model_family", &WorkStealCandidate::model_family);

  py::class_<ClusterRouter>(m, "ClusterRouter")
      .def(py::init([](ClusterTopology topology, RouterConfig config) {
             return std::make_unique<ClusterRouter>(
                 std::move(topology), PerformanceAtlas::Default(), config);
           }),
           py::arg("topology"), py::arg("config") = RouterConfig{})
      .def_property_readonly("topology", &ClusterRouter::Topology,
                             py::return_value_policy::reference_internal)
      .def("init_workers", &ClusterRouter::InitWorkers,
           py::arg("initial_alphas"), py::arg("kv_free_bytes"))
      .def("get_worker_state",
           [](const ClusterRouter& self, int gpu_id) -> std::optional<WorkerState> {
             WorkerState ws;
             if (!self.GetWorkerState(gpu_id, &ws)) return std::nullopt;
             return ws;
           },
           py::arg("gpu_id"))
      .def("update_telemetry", &ClusterRouter::UpdateTelemetry,
           py::arg("gpu_id"), py::arg("expert_alpha") = std::nullopt,
           py::arg("kv_free_bytes") = std::nullopt,
           py::arg("telemetry_seq") = std::nullopt)
      .def("set_colocated_ar_count", &ClusterRouter::SetColocatedArCount,
           py::arg("gpu_id"), py::arg("count"))
      .def("set_active_dit", &ClusterRouter::SetActiveDit,
           py::arg("gpu_id"), py::arg("resolution"), py::arg("remaining_ms"))
      .def("begin_p2p_transfer", &ClusterRouter::BeginP2pTransfer,
           py::arg("src_gpu"), py::arg("dst_gpu"))
      .def("end_p2p_transfer", &ClusterRouter::EndP2pTransfer,
           py::arg("src_gpu"), py::arg("dst_gpu"))
      .def("begin_h2d_transfer", &ClusterRouter::BeginH2dTransfer,
           py::arg("gpu_id"))
      .def("end_h2d_transfer", &ClusterRouter::EndH2dTransfer,
           py::arg("gpu_id"))
      .def("active_p2p_count", &ClusterRouter::ActiveP2pCount,
           py::arg("src_gpu"), py::arg("dst_gpu"))
      .def("record_map_sample", &ClusterRouter::RecordMapSample,
           py::arg("map_ms"), py::arg("missing_frac"))
      .def("estimated_full_map_ms", &ClusterRouter::EstimatedFullMapMs)
      .def("set_ar_tdm_params", &ClusterRouter::SetArTdmParams,
           py::arg("ar_a_ms"), py::arg("ar_b_ms"), py::arg("tpot_slo_ms"))
      .def("select_initial_gpu", &ClusterRouter::SelectInitialGpu, py::arg("req"))
      .def("select_oom_retry_gpu", &ClusterRouter::SelectOomRetryGpu,
           py::arg("failed_gpu"), py::arg("gpu_busy") = std::vector<int>{},
           py::arg("min_kv_bytes") = 0)
      .def("plan_transition",
           [](ClusterRouter& self, const TransitionRequest& req) -> RouteDecision {
             RouteDecision dec;
             if (!self.PlanTransition(req, &dec)) {
               throw py::value_error("ClusterRouter::PlanTransition invalid src_gpu");
             }
             return dec;
           },
           py::arg("req"))
      .def("select_work_steal", &ClusterRouter::SelectWorkSteal,
           py::arg("idle_gpu"), py::arg("now_ms"), py::arg("candidates"))
      .def("reserve_queue", &ClusterRouter::ReserveQueue,
           py::arg("gpu_id"), py::arg("delta_ms"))
      .def("release_queue", &ClusterRouter::ReleaseQueue,
           py::arg("gpu_id"), py::arg("delta_ms"))
      .def("release_kv", &ClusterRouter::ReleaseKv, py::arg("gpu_id"),
           py::arg("bytes"), py::arg("latest_kv_free_bytes") = std::nullopt,
           py::arg("telemetry_seq") = std::nullopt)
      .def("reassign_dit_reservation", &ClusterRouter::ReassignDitReservation,
           py::arg("old_gpu"), py::arg("new_gpu"), py::arg("est_dit_ms"),
           py::arg("kv_bytes_to_move"), py::arg("release_kv_on_new"));

  // --- GpuWaitQueue ---

  py::class_<QueueWaiter>(m, "QueueWaiter")
      .def(py::init([](uint64_t waiter_id, double enqueue_ms,
                       int64_t est_mem_bytes, double est_exec_ms,
                       double slo_deadline_ms, int op_priority,
                       bool session_slo_intact, int completed_turns) {
             return QueueWaiter{waiter_id,        enqueue_ms,
                                est_mem_bytes,    est_exec_ms,
                                slo_deadline_ms,  op_priority,
                                session_slo_intact, completed_turns};
           }),
           py::arg("waiter_id") = 0, py::arg("enqueue_ms") = 0.0,
           py::arg("est_mem_bytes") = 0, py::arg("est_exec_ms") = 0.0,
           py::arg("slo_deadline_ms") = 0.0, py::arg("op_priority") = 1,
           py::arg("session_slo_intact") = true, py::arg("completed_turns") = 0)
      .def_readwrite("waiter_id", &QueueWaiter::waiter_id)
      .def_readwrite("enqueue_ms", &QueueWaiter::enqueue_ms)
      .def_readwrite("est_mem_bytes", &QueueWaiter::est_mem_bytes)
      .def_readwrite("est_exec_ms", &QueueWaiter::est_exec_ms)
      .def_readwrite("slo_deadline_ms", &QueueWaiter::slo_deadline_ms)
      .def_readwrite("op_priority", &QueueWaiter::op_priority)
      .def_readwrite("session_slo_intact", &QueueWaiter::session_slo_intact)
      .def_readwrite("completed_turns", &QueueWaiter::completed_turns);

  py::class_<QueueSelection>(m, "QueueSelection")
      .def_readonly("waiter_id", &QueueSelection::waiter_id)
      .def_readonly("chosen_index", &QueueSelection::chosen_index)
      .def_readonly("reordered", &QueueSelection::reordered)
      .def_readonly("memory_bypass", &QueueSelection::memory_bypass)
      .def_readonly("starvation_promoted", &QueueSelection::starvation_promoted);

  py::class_<QueueStats>(m, "QueueStats")
      .def_readonly("dispatches_total", &QueueStats::dispatches_total)
      .def_readonly("reorders_total", &QueueStats::reorders_total)
      .def_readonly("memory_bypasses_total", &QueueStats::memory_bypasses_total)
      .def_readonly("starvation_promotions_total",
                    &QueueStats::starvation_promotions_total);

  py::class_<GpuWaitQueue>(m, "GpuWaitQueue")
      .def(py::init([](QueueMode mode) {
             return std::make_unique<GpuWaitQueue>(QueuePolicy{mode});
           }),
           py::arg("mode") = QueueMode::kMemorySlack)
      .def_property(
          "mode",
          [](const GpuWaitQueue& self) { return self.Policy().mode; },
          [](GpuWaitQueue& self, QueueMode mode) {
            self.SetPolicy(QueuePolicy{mode});
          })
      .def("stats", &GpuWaitQueue::Stats)
      .def("peek_next", &GpuWaitQueue::PeekNext, py::arg("waiters"),
           py::arg("now_ms"), py::arg("live_free_mem_bytes"))
      .def("select",
           [](GpuWaitQueue& self, std::vector<QueueWaiter> waiters,
              double now_ms, int64_t live_free_mem_bytes) {
             return self.SelectAndPop(waiters, now_ms, live_free_mem_bytes);
           },
           py::arg("waiters"), py::arg("now_ms"),
           py::arg("live_free_mem_bytes"));

  // --- EdfScheduler ---

  py::class_<EdfDiagnostics>(m, "EdfDiagnostics")
      .def_readonly("ar_a_ms", &EdfDiagnostics::ar_a_ms)
      .def_readonly("ar_b_ms", &EdfDiagnostics::ar_b_ms)
      .def_readonly("ar_sigma_ms", &EdfDiagnostics::ar_sigma_ms)
      .def_readonly("ar_a_init", &EdfDiagnostics::ar_a_init)
      .def_readonly("ar_b_init", &EdfDiagnostics::ar_b_init)
      .def_readonly("pre_c_ms_per_tok", &EdfDiagnostics::pre_c_ms_per_tok)
      .def_readonly("pre_sigma_ms", &EdfDiagnostics::pre_sigma_ms)
      .def_readonly("pre_init", &EdfDiagnostics::pre_init)
      .def_readonly("guard_layer_ms", &EdfDiagnostics::guard_layer_ms)
      .def_readonly("guard_attn_ms", &EdfDiagnostics::guard_attn_ms)
      .def_readonly("guard_mlp_ms", &EdfDiagnostics::guard_mlp_ms)
      .def_readonly("guard_prefill_ms", &EdfDiagnostics::guard_prefill_ms)
      .def("as_dict", [](const EdfDiagnostics& d) {
        py::dict out;
        out["seg_c_ms_per_tok"] = std::vector<double>(
            d.seg_c_ms_per_tok, d.seg_c_ms_per_tok + kNumSegmentKinds);
        out["seg_sigma_ms"] = std::vector<double>(
            d.seg_sigma_ms, d.seg_sigma_ms + kNumSegmentKinds);
        out["seg_init"] =
            std::vector<int>(d.seg_init, d.seg_init + kNumSegmentKinds);
        out["ar_a_ms"] = d.ar_a_ms;
        out["ar_b_ms"] = d.ar_b_ms;
        out["ar_sigma_ms"] = d.ar_sigma_ms;
        out["ar_a_init"] = static_cast<bool>(d.ar_a_init);
        out["ar_b_init"] = static_cast<bool>(d.ar_b_init);
        out["pre_c_ms_per_tok"] = d.pre_c_ms_per_tok;
        out["pre_sigma_ms"] = d.pre_sigma_ms;
        out["pre_init"] = static_cast<bool>(d.pre_init);
        out["guard_layer_ms"] = d.guard_layer_ms;
        out["guard_attn_ms"] = d.guard_attn_ms;
        out["guard_mlp_ms"] = d.guard_mlp_ms;
        out["guard_prefill_ms"] = d.guard_prefill_ms;
        return out;
      });

  py::class_<EdfScheduler>(m, "EdfScheduler")
      .def(py::init([](double tpot_slo_ms, int hard_batch_cap) {
             return std::make_unique<EdfScheduler>(
                 EdfConfig{tpot_slo_ms, hard_batch_cap});
           }),
           py::arg("tpot_slo_ms") = 101.4, py::arg("hard_batch_cap") = 0)
      .def("record_segment_sample", &EdfScheduler::RecordSegmentSample,
           py::arg("kind"), py::arg("dt_ms"), py::arg("n_tokens"))
      .def("predicted_segment_ms", &EdfScheduler::PredictedSegmentMs,
           py::arg("kind"), py::arg("n_tokens"))
      .def("record_ar_batch_sample", &EdfScheduler::RecordArBatchSample,
           py::arg("batch_dt_ms"), py::arg("batch_width"))
      .def("predicted_ar_step_ms", &EdfScheduler::PredictedArStepMs,
           py::arg("batch_width"))
      .def("record_prefill_sample", &EdfScheduler::RecordPrefillSample,
           py::arg("dt_ms"), py::arg("n_in_tokens"))
      .def("guard_ms", &EdfScheduler::GuardMs,
           py::arg("kind") = SegmentKind::kLayer)
      .def("analytical_max_batch", &EdfScheduler::AnalyticalMaxBatch,
           py::arg("override_tpot_slo_ms") = -1.0,
           py::arg("hbm_batch_cap") = 0)
      .def("is_feasible", &EdfScheduler::IsFeasible, py::arg("max_gap_ms"),
           py::arg("override_tpot_slo_ms") = -1.0, py::arg("batch_width") = 1,
           py::arg("kind") = SegmentKind::kLayer)
      .def("should_yield", &EdfScheduler::ShouldYield, py::arg("now_s"),
           py::arg("earliest_deadline_s"), py::arg("next_kind"),
           py::arg("n_tokens"), py::arg("active_batch_width"))
      .def("should_yield_for_prefill", &EdfScheduler::ShouldYieldForPrefill,
           py::arg("now_s"), py::arg("prefill_deadline_s"),
           py::arg("next_kind"), py::arg("seg_n_tokens"),
           py::arg("prefill_n_in_tokens"))
      .def("select_microbatch",
           [](const EdfScheduler& self, double now_s,
              const std::vector<double>& deadlines_s,
              const std::vector<double>& tpot_slos_ms,
              int hbm_batch_cap) {
             std::vector<size_t> due;
             std::vector<size_t> deferred;
             const double* slos_ptr =
                 (tpot_slos_ms.size() == deadlines_s.size() &&
                  !tpot_slos_ms.empty())
                     ? tpot_slos_ms.data()
                     : nullptr;
             self.SelectMicrobatch(now_s, deadlines_s.data(), slos_ptr,
                                   deadlines_s.size(), hbm_batch_cap, &due,
                                   &deferred);
             return std::make_pair(std::move(due), std::move(deferred));
           },
           py::arg("now_s"), py::arg("deadlines_s"),
           py::arg("tpot_slos_ms") = std::vector<double>{},
           py::arg("hbm_batch_cap") = 0)
      .def("should_admit_prefill", &EdfScheduler::ShouldAdmitPrefill,
           py::arg("now_s"), py::arg("prefill_deadline_s"),
           py::arg("n_in_tokens"), py::arg("earliest_decode_deadline_s"),
           py::arg("live_decode_count"))
      .def("diagnostics", &EdfScheduler::Diagnostics);
}
