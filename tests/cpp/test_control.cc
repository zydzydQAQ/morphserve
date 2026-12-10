// Copyright 2026 Crossfade Authors.
// Table-driven interface tests for `libcrossfade_control.so`.

#include "cluster_router.h"
#include "control_c_api.h"
#include "edf_scheduler.h"
#include "gpu_wait_queue.h"
#include "test_harness.h"
#include "topology_atlas.h"

#include <cmath>
#include <vector>

namespace {

using namespace crossfade::control;

TEST(TopologyAtlas, TiersAndFlowShopRecurrence) {
  const auto topo = ClusterTopology::FromMeasurements(
      16, 8, 10.6, 9.55, 1.12, 12.32, 11.07, 3.0, 8.0);
  EXPECT_EQ(topo.Tier(0, 0), FabricTier::kSelf);
  EXPECT_EQ(topo.Tier(0, 3), FabricTier::kIntraHalf);
  EXPECT_EQ(topo.Tier(0, 5), FabricTier::kInterSocket);
  EXPECT_EQ(topo.Tier(0, 8), FabricTier::kInterNode);
  EXPECT_NEAR(topo.HandoffMs(0, 1), 3.0, 1e-6);
  EXPECT_NEAR(topo.HandoffMs(0, 8), 8.0, 1e-6);
  EXPECT_NEAR(topo.EffectiveH2dGbps(0, 1), 11.07, 1e-6);
  EXPECT_NEAR(topo.EffectiveH2dGbps(0, 2), 5.535, 1e-3);

  // Eq. (3) pure analytical flow-shop recurrence (zero LUTs).
  struct Case {
    double alpha;
    bool post_evict;
    double step1_ms;
    bool expect_zero;
  };
  const Case kCases[] = {
      {1.0, false, 1149.0, true},
      {0.0, false, 1149.0, false},
      {0.0, true, 1149.0, false},
      {0.5, false, 279.0, false},
  };
  for (const auto& tc : kCases) {
    const auto est = PerformanceAtlas::EstimatePipelineAnalytical(
        tc.alpha, tc.post_evict, 12446LL * kMiB, 11.07, tc.step1_ms, 11.41, 0.90,
        28);
    if (tc.expect_zero) {
      EXPECT_NEAR(est.exposed_stall_ms, 0.0, 1e-6);
    } else {
      EXPECT_GT(est.exposed_stall_ms, 0.0);
      if (tc.post_evict && tc.alpha == 0.0) {
        EXPECT_NEAR(est.exposed_stall_ms, est.raw_h2d_ms, 1e-3);
      }
    }
  }
  EXPECT_GT(PerformanceAtlas::DitStepStretchFactor(512, 4), 1.5);
  EXPECT_NEAR(PerformanceAtlas::DitStepStretchFactor(512, 0), 1.0, 1e-6);
}

TEST(ClusterRouter, ZeroMagicDualPathCrossoverAndTelemetryMonotonicity) {
  auto topo = ClusterTopology::FromMeasurements(
      16, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0);
  RouterConfig cfg;
  ClusterRouter router(topo, PerformanceAtlas::Default(), cfg);

  std::vector<WorkerRole> roles(16, WorkerRole::kHybrid);
  std::vector<double> alphas(16, 1.0);
  alphas[0] = 0.0;  // Cold source GPU 0; warm peers 1..15.
  std::vector<int64_t> kv_free(16, 8LL * kGiB);
  router.InitWorkers(roles, alphas, kv_free);

  // Small KV (16 MiB) on cold GPU 0 prefers Path A state_ship to intra-half peer.
  TransitionRequest req;
  req.src_gpu = 0;
  req.kv_bytes = 16LL * kMiB;
  req.est_dit_ms = 5000.0;
  RouteDecision dec;
  ASSERT_TRUE(router.PlanTransition(req, &dec));
  EXPECT_EQ(dec.path, RoutePath::kStateShip);
  EXPECT_EQ(dec.ship_mode, ShipMode::kNcclDual);
  EXPECT_EQ(dec.hop_tier, FabricTier::kIntraHalf);
  EXPECT_EQ(dec.reserved_kv_bytes, 16LL * kMiB);

  // Verify KV reservation and monotonic telemetry_seq enforcement.
  WorkerState ws_dst;
  ASSERT_TRUE(router.GetWorkerState(dec.dst_gpu, &ws_dst));
  EXPECT_EQ(ws_dst.kv_free_bytes, 8LL * kGiB - 16LL * kMiB);
  router.UpdateTelemetry(dec.dst_gpu, std::nullopt, 7LL * kGiB, 10);
  router.UpdateTelemetry(dec.dst_gpu, std::nullopt, 2LL * kGiB, 9);  // Stale seq ignored.
  ASSERT_TRUE(router.GetWorkerState(dec.dst_gpu, &ws_dst));
  EXPECT_EQ(ws_dst.kv_free_bytes, 7LL * kGiB - 16LL * kMiB);

  // Pure Eq. (4) cross-node bandwidth pricing (no 128 MiB magic cap):
  // when all intra-node peers are busy (4500 ms) and only cross-node GPU 8 is idle,
  // 24 MiB bridge ships cross-node (~30 ms < ~262 ms morph), whereas 1.5 GiB KV
  // stays local (~1446 ms > ~945 ms morph).
  router.ReleaseQueue(dec.dst_gpu, 5000.0);
  router.ReleaseKv(dec.dst_gpu, dec.reserved_kv_bytes);
  for (int g = 1; g < 16; ++g) {
    if (g != 8) router.ReserveQueue(g, 4500.0);
  }
  TransitionRequest bridge_req;
  bridge_req.src_gpu = 0;
  bridge_req.arch = CptgArch::kBridgeMllmDit;
  bridge_req.model_family = ModelFamily::kInternVlU;
  bridge_req.bridge_bytes = 24LL * kMiB;
  bridge_req.gen_expert_bytes = 4352LL * kMiB;
  bridge_req.dit_step1_ms = 190.0;
  bridge_req.resolution = 1024;
  bridge_req.est_dit_ms = 3800.0;
  RouteDecision bridge_dec;
  ASSERT_TRUE(router.PlanTransition(bridge_req, &bridge_dec));
  EXPECT_EQ(bridge_dec.path, RoutePath::kStateShip);
  EXPECT_EQ(bridge_dec.dst_gpu, 8);
  router.ReleaseQueue(8, 3800.0);
  router.ReleaseKv(8, bridge_dec.reserved_kv_bytes);

  TransitionRequest heavy_kv_req;
  heavy_kv_req.src_gpu = 0;
  heavy_kv_req.arch = CptgArch::kTightMot;
  heavy_kv_req.model_family = ModelFamily::kBagel;
  heavy_kv_req.kv_bytes = 1536LL * kMiB;
  heavy_kv_req.gen_expert_bytes = 12446LL * kMiB;
  heavy_kv_req.dit_step1_ms = 287.0;
  heavy_kv_req.resolution = 1024;
  heavy_kv_req.est_dit_ms = 5740.0;
  RouteDecision heavy_dec;
  ASSERT_TRUE(router.PlanTransition(heavy_kv_req, &heavy_dec));
  EXPECT_EQ(heavy_dec.path, RoutePath::kInPlaceMorph);
  EXPECT_EQ(heavy_dec.dst_gpu, 0);
}

TEST(ClusterRouter, LateBindingWorkStealingMaximizesPureLatencyGain) {
  auto topo = ClusterTopology::FromMeasurements(
      16, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0);
  RouterConfig cfg;
  ClusterRouter router(topo, PerformanceAtlas::Default(), cfg);
  router.InitWorkers(std::vector<WorkerRole>(16, WorkerRole::kHybrid),
                     std::vector<double>(16, 1.0),
                     std::vector<int64_t>(16, 4LL * kGiB));

  std::vector<WorkStealCandidate> cands = {
      // Heavy cross-node KV (1.5 GiB -> ~1446 ms ship) with 1000 ms wait: negative gain.
      {1, 0, 0, 1000.0, 1536LL * kMiB, 1536LL * kMiB, 12446LL * kMiB, 287.0, 512,
       CptgArch::kTightMot, ModelFamily::kBagel},
      // Compact cross-node bridge (1 MiB -> ~9 ms ship) with 5000 ms wait: ~4991 ms gain.
      {2, 0, 0, 5000.0, 64LL * kMiB, 1LL * kMiB, 4096LL * kMiB, 200.0, 512,
       CptgArch::kBridgeMllmDit, ModelFamily::kInternVlU},
  };
  EXPECT_EQ(router.SelectWorkSteal(/*idle_gpu=*/8, 0.0, cands), 1);
}

TEST(GpuWaitQueue, MemoryBypassEdfSrptAndAntiStarvation) {
  GpuWaitQueue q(QueuePolicy{QueueMode::kMemorySlack, 45000.0, 5});

  std::vector<QueueWaiter> waiters = {
      {1, 0.0, 8LL * kGiB, 5000.0, 30000.0, 1, 0, true, 0},
      {2, 10.0, 1LL * kGiB, 2000.0, 20000.0, 1, 0, true, 1},
  };
  auto sel = q.SelectAndPop(waiters, 100.0, 2LL * kGiB);
  ASSERT_TRUE(sel.has_value());
  EXPECT_EQ(sel->waiter_id, 2U);
  EXPECT_TRUE(sel->reordered);
  EXPECT_TRUE(sel->memory_bypass);
  ASSERT_EQ(waiters.size(), 1U);
  EXPECT_EQ(waiters[0].bypass_count, 1);

  std::vector<QueueWaiter> aged = {
      {10, 0.0, 1LL * kGiB, 8000.0, 20000.0, 1, 0, false, 0},
      {11, 95000.0, 1LL * kGiB, 1000.0, 120000.0, 1, 0, true, 1},
  };
  auto sel2 = q.SelectAndPop(aged, 96000.0, 8LL * kGiB);
  ASSERT_TRUE(sel2.has_value());
  EXPECT_EQ(sel2->waiter_id, 10U);
  EXPECT_TRUE(sel2->starvation_promoted);
}

TEST(EdfScheduler, AdaptiveChunkHierarchicalQuantumAndCoalescing) {
  EdfScheduler edf(EdfConfig{28, 101.4, 12.0, 10.0, 50.0, 8});
  // Eq. (1): floor((101.4 - 50.0 - 12.0) / 10.0) = 3.
  EXPECT_EQ(edf.AdaptiveChunkLayers(-1.0, 1), 3);
  EXPECT_LE(edf.AdaptiveChunkLayers(-1.0, 4), 3);

  // Hierarchical quantum selection under CUDA Graph (14.2 ms AR, 2 ms guard).
  EdfScheduler cg_edf(EdfConfig{28, 50.0, 2.0, 10.2, 14.2, 8});
  EXPECT_EQ(cg_edf.SelectQuantumTier(50.0, 1, 10.2, 3.7, 2.6),
            PreemptionQuantum::kLayer);
  EXPECT_EQ(cg_edf.SelectQuantumTier(50.0, 1, 40.6, 14.2, 9.3),
            PreemptionQuantum::kCfgBranch);
  EXPECT_EQ(cg_edf.SelectQuantumTier(28.4, 1, 40.6, 14.2, 9.3),
            PreemptionQuantum::kSubLayer);

  // Eq. (2) + Algorithm 1: close follower coalesces, far follower defers.
  const double now_s = 10.0;
  const double deadlines[3] = {10.055, 10.080, 10.250};
  std::vector<size_t> due;
  std::vector<size_t> deferred;
  edf.SelectMicrobatch(now_s, deadlines, 3, false, &due, &deferred);
  ASSERT_EQ(due.size(), 2U);
  EXPECT_EQ(due[0], 0U);
  EXPECT_EQ(due[1], 1U);
  ASSERT_EQ(deferred.size(), 1U);
  EXPECT_EQ(deferred[0], 2U);

  // Leader protection: if batching breaks feasible solo leader, reject follower.
  const double tight_dl[2] = {10.051, 10.060};
  edf.SelectMicrobatch(now_s, tight_dl, 2, false, &due, &deferred);
  ASSERT_EQ(due.size(), 1U);
  EXPECT_EQ(due[0], 0U);
}

TEST(ControlCApi, BinaryAbiSmokeAndWideNodeHalfGroup) {
  CfTopologyC topo{8, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0};
  CfRouterConfigC cfg{0, 1, 1, 11.41, 0.90, 1, 1, -1.0};
  cf_router_t* r = cf_router_create(&topo, &cfg);
  ASSERT_TRUE(r != nullptr);

  const int roles[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const double alphas[8] = {0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const int64_t kv_free[8] = {8LL * kGiB, 8LL * kGiB, 8LL * kGiB, 8LL * kGiB,
                              8LL * kGiB, 8LL * kGiB, 8LL * kGiB, 8LL * kGiB};
  EXPECT_EQ(cf_router_init_workers(r, 8, roles, alphas, kv_free), CF_CTRL_OK);

  CfRouteRequestC req{0, 0, 0, 8LL * kMiB, 0, 12446LL * kMiB, 287.0, 20, 512,
                      5000.0, 0.0, 0.0, 0};
  CfRouteDecisionC dec{};
  EXPECT_EQ(cf_router_plan_transition(r, &req, 0, nullptr, nullptr, &dec),
            CF_CTRL_OK);
  EXPECT_EQ(dec.path, 1);  // state_ship
  EXPECT_NE(dec.dst_gpu, 0);
  cf_router_destroy(r);

  cf_edf_t* edf = cf_edf_create(28, 101.4, 12.0, 10.0, 50.0, 8);
  ASSERT_TRUE(edf != nullptr);
  EXPECT_EQ(cf_edf_adaptive_chunk_layers(edf, -1.0, 1), 3);
  EXPECT_EQ(cf_edf_select_quantum_tier(edf, 28.4, 1, 40.6, 14.2, 9.3), 2);
  cf_edf_destroy(edf);

  cf_queue_t* q = cf_queue_create(0, 45000.0, 5);
  ASSERT_TRUE(q != nullptr);
  CfQueueWaiterC ws[2] = {
      {1, 0.0, 4LL * kGiB, 5000.0, 20000.0, 1, 0, 1, 0},
      {2, 5.0, 1LL * kGiB, 1000.0, 15000.0, 1, 0, 1, 1},
  };
  CfQueueSelectionC sel{};
  EXPECT_EQ(cf_queue_select_and_pop(q, ws, 2, 10.0, 2LL * kGiB, &sel),
            CF_CTRL_OK);
  EXPECT_EQ(sel.waiter_id, 2U);
  EXPECT_EQ(ws[0].bypass_count, 1);
  cf_queue_destroy(q);

  // 16-GPU single node splits cleanly into two 8-GPU halves (matching Python).
  const auto wide = ClusterTopology::FromMeasurements(
      16, 16, 10.6, 9.55, 1.12, 12.32, 11.07, 3.0, 8.0);
  EXPECT_EQ(wide.Tier(0, 7), FabricTier::kIntraHalf);
  EXPECT_EQ(wide.Tier(0, 8), FabricTier::kInterSocket);
}

}  // namespace

#if !defined(CROSSFADE_USE_GTEST)
int main() { return RunAllCrossfadeTests(); }
#endif
