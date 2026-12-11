// Copyright 2026 Crossfade Authors.
// Table-driven interface tests for `crossfade_control` (C++17 Control Plane).

#include "crossfade/control/cluster_router.h"
#include "crossfade/control/edf_scheduler.h"
#include "crossfade/control/gpu_wait_queue.h"
#include "crossfade/control/topology_atlas.h"
#include "test_harness.h"

#include <cmath>
#include <vector>

namespace {

using namespace crossfade::control;

TEST(TopologyAtlas, TiersAndFlowShopRecurrence) {
  const auto topo = ClusterTopology::FromMeasurements(
      16, 8, 10.6, 9.55, 1.12, 12.32, 11.07, 3.0, 8.0, 19.67, 9.98, 1.12);
  EXPECT_EQ(topo.Tier(0, 0), FabricTier::kSelf);
  EXPECT_EQ(topo.Tier(0, 3), FabricTier::kIntraHalf);
  EXPECT_EQ(topo.Tier(0, 5), FabricTier::kInterSocket);
  EXPECT_EQ(topo.Tier(0, 8), FabricTier::kInterNode);
  EXPECT_NEAR(topo.HandoffMs(0, 1), 3.0, 1e-6);
  EXPECT_NEAR(topo.HandoffMs(0, 8), 8.0, 1e-6);
  EXPECT_NEAR(topo.EffectiveH2dGbps(0, 1), 11.07, 1e-6);
  EXPECT_NEAR(topo.EffectiveH2dGbps(0, 2), 5.535, 1e-3);
  EXPECT_NEAR(topo.EffectiveP2pGbps(0, 1, 1, 1, 1), 10.6, 1e-6);
  EXPECT_NEAR(topo.EffectiveP2pGbps(0, 1, 2, 1, 1), 9.835, 1e-3);
  EXPECT_NEAR(topo.EffectiveP2pGbps(0, 8, 1, 1, 2), 0.56, 1e-3);

  const auto slow = ClusterTopology::FromMeasurements(
      4, 2, 0.2, 0.2, 0.1, 0.2, 0.2, 1.0, 5.0);
  EXPECT_NEAR(slow.EffectiveP2pGbps(0, 2, 1, 1, 1), 0.1, 1e-6);
  EXPECT_NEAR(slow.EffectiveP2pGbps(0, 2, 1, 1, 2), 0.05, 1e-6);

  const auto wide = ClusterTopology::FromMeasurements(
      16, 16, 10.6, 9.55, 1.12, 12.32, 11.07, 3.0, 8.0);
  EXPECT_EQ(wide.Tier(0, 7), FabricTier::kIntraHalf);
  EXPECT_EQ(wide.Tier(0, 8), FabricTier::kInterSocket);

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
        tc.alpha, tc.post_evict, 12446LL * kMiB, 11.07, tc.step1_ms, 11.41, 28);
    if (tc.expect_zero) {
      EXPECT_NEAR(est.exposed_stall_ms, 0.0, 1e-6);
    } else {
      EXPECT_GT(est.exposed_stall_ms, 0.0);
      if (tc.post_evict && tc.alpha == 0.0) {
        EXPECT_NEAR(est.exposed_stall_ms, est.raw_h2d_ms, 1e-3);
      }
    }
  }
  EXPECT_NEAR(PerformanceAtlas::DitStepStretchFactor(0, 50.0, 100.0, 10.0), 1.0, 1e-6);
  EXPECT_NEAR(PerformanceAtlas::DitStepStretchFactor(2, 0.0, 100.0, 10.0), 1.0, 1e-6);
  EXPECT_NEAR(PerformanceAtlas::DitStepStretchFactor(1, 50.0, 100.0, 10.0), 2.0, 1e-6);
  EXPECT_NEAR(PerformanceAtlas::DitStepStretchFactor(4, 95.0, 100.0, 10.0), 10.5, 1e-6);
}

TEST(ClusterRouter, ZeroMagicDualPathCrossoverAndTelemetryMonotonicity) {
  auto topo = ClusterTopology::FromMeasurements(
      16, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0, 19.67, 9.98, 1.12);
  RouterConfig cfg;
  ClusterRouter router(topo, PerformanceAtlas::Default(), cfg);

  std::vector<double> alphas(16, 1.0);
  alphas[0] = 0.0;
  std::vector<int64_t> kv_free(16, 8LL * kGiB);
  router.InitWorkers(alphas, kv_free);

  TransitionRequest req;
  req.src_gpu = 0;
  req.kv_bytes = 16LL * kMiB;
  req.gen_expert_bytes = 12446LL * kMiB;
  req.dit_step1_ms = 287.0;
  req.dit_total_steps = 20;
  req.num_layers = 28;
  req.est_dit_ms = 5000.0;
  RouteDecision dec;
  ASSERT_TRUE(router.PlanTransition(req, &dec));
  EXPECT_EQ(dec.path, RoutePath::kStateShip);
  EXPECT_EQ(dec.ship_mode, ShipMode::kNcclDual);
  EXPECT_EQ(dec.hop_tier, FabricTier::kIntraHalf);
  EXPECT_EQ(dec.reserved_kv_bytes, 16LL * kMiB);

  WorkerState ws_dst;
  ASSERT_TRUE(router.GetWorkerState(dec.dst_gpu, &ws_dst));
  EXPECT_EQ(ws_dst.kv_free_bytes, 8LL * kGiB - 16LL * kMiB);
  router.UpdateTelemetry(dec.dst_gpu, std::nullopt, 7LL * kGiB, 10);
  router.UpdateTelemetry(dec.dst_gpu, std::nullopt, 2LL * kGiB, 9);
  ASSERT_TRUE(router.GetWorkerState(dec.dst_gpu, &ws_dst));
  EXPECT_EQ(ws_dst.kv_free_bytes, 7LL * kGiB - 16LL * kMiB);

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
  bridge_req.dit_total_steps = 20;
  bridge_req.num_layers = 20;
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
  heavy_kv_req.dit_total_steps = 20;
  heavy_kv_req.num_layers = 28;
  heavy_kv_req.resolution = 1024;
  heavy_kv_req.est_dit_ms = 5740.0;
  RouteDecision heavy_dec;
  ASSERT_TRUE(router.PlanTransition(heavy_kv_req, &heavy_dec));
  EXPECT_EQ(heavy_dec.path, RoutePath::kInPlaceMorph);
  EXPECT_EQ(heavy_dec.dst_gpu, 0);
  router.ReleaseQueue(0, 5740.0);

  TransitionRequest mid_kv_req = heavy_kv_req;
  mid_kv_req.kv_bytes = 512LL * kMiB;
  mid_kv_req.est_dit_ms = 0.0;
  mid_kv_req.now_ms = 2000.0;
  RouteDecision mid_free;
  ASSERT_TRUE(router.PlanTransition(mid_kv_req, &mid_free));
  EXPECT_EQ(mid_free.path, RoutePath::kStateShip);
  EXPECT_EQ(mid_free.dst_gpu, 8);
  router.ReleaseKv(8, mid_free.reserved_kv_bytes);

  router.BeginP2pTransfer(1, 9);
  EXPECT_EQ(router.ActiveP2pCount(0, 8), 1);
  RouteDecision mid_contended;
  ASSERT_TRUE(router.PlanTransition(mid_kv_req, &mid_contended));
  EXPECT_EQ(mid_contended.path, RoutePath::kInPlaceMorph);
  EXPECT_EQ(mid_contended.dst_gpu, 0);
  router.EndP2pTransfer(1, 9);
  EXPECT_EQ(router.ActiveP2pCount(0, 8), 0);

  RouterConfig static_cfg;
  static_cfg.use_live_contention = false;
  ClusterRouter static_router(topo, PerformanceAtlas::Default(), static_cfg);
  static_router.InitWorkers(alphas, kv_free);
  for (int g = 1; g < 16; ++g) {
    if (g != 8) static_router.ReserveQueue(g, 4500.0);
  }
  static_router.BeginP2pTransfer(1, 9);
  RouteDecision mid_static;
  ASSERT_TRUE(static_router.PlanTransition(mid_kv_req, &mid_static));
  EXPECT_EQ(mid_static.path, RoutePath::kStateShip);
  EXPECT_EQ(mid_static.dst_gpu, 8);
  static_router.EndP2pTransfer(1, 9);

  EXPECT_NEAR(router.EstimatedFullMapMs(), 0.0, 1e-12);
  router.RecordMapSample(5.5, 0.5);
  EXPECT_NEAR(router.EstimatedFullMapMs(), 11.0, 1e-6);
  router.RecordMapSample(19.0, 1.0);
  EXPECT_NEAR(router.EstimatedFullMapMs(), 12.0, 1e-6);

  ClusterRouter cont_router(
      ClusterTopology::FromMeasurements(4, 4, 10.6, 9.55, 1.12, 11.04, 11.04),
      PerformanceAtlas::Default(), RouterConfig{});
  cont_router.InitWorkers({0.40, 0.20, 0.60, 0.85},
                          std::vector<int64_t>(4, 4LL * kGiB));
  InitialPlaceRequest ar_req;
  ar_req.modality = ModalityPlan::kArOnly;
  ar_req.arch = CptgArch::kTightMot;
  ar_req.min_kv_bytes = 64LL * kMiB;
  ar_req.gpu_busy = {0, 0, 0, 0};
  EXPECT_EQ(cont_router.SelectInitialGpu(ar_req), 1);

  InitialPlaceRequest cot_req = ar_req;
  cot_req.modality = ModalityPlan::kCotThenDit;
  EXPECT_EQ(cont_router.SelectInitialGpu(cot_req), 3);

  InitialPlaceRequest pre_req;
  pre_req.modality = ModalityPlan::kArOnly;
  pre_req.preemptive = true;
  pre_req.max_preemptions_per_gpu = 4;
  pre_req.gpu_busy = {1, 1, 1, 1};
  pre_req.active_dit_ranks = {1, 1, 1, 1};
  pre_req.active_preemptions = {0, 0, 0, 0};
  pre_req.active_dit_height = {1024, 768, 512, 1024};
  EXPECT_EQ(cont_router.SelectInitialGpu(pre_req), 2);
}

TEST(ClusterRouter, LateBindingWorkStealingMaximizesPureLatencyGain) {
  auto topo = ClusterTopology::FromMeasurements(
      16, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0, 19.67, 9.98, 1.12);
  RouterConfig cfg;
  ClusterRouter router(topo, PerformanceAtlas::Default(), cfg);
  router.InitWorkers(std::vector<double>(16, 1.0),
                     std::vector<int64_t>(16, 4LL * kGiB));

  std::vector<WorkStealCandidate> cands = {
      {1, 0, 0, 1000.0, 1536LL * kMiB, 1536LL * kMiB, 12446LL * kMiB, 287.0, 28,
       512, CptgArch::kTightMot, ModelFamily::kBagel},
      {2, 0, 0, 5000.0, 64LL * kMiB, 1LL * kMiB, 4096LL * kMiB, 200.0, 20, 512,
       CptgArch::kBridgeMllmDit, ModelFamily::kInternVlU},
  };
  EXPECT_EQ(router.SelectWorkSteal(/*idle_gpu=*/8, 0.0, cands), 1);
}

TEST(GpuWaitQueue, MemoryBypassMooreHodgsonBucketsAndSelfScaledOverdue) {
  GpuWaitQueue q(QueuePolicy{QueueMode::kMemorySlack});

  std::vector<QueueWaiter> waiters = {
      {1, 0.0, 8LL * kGiB, 5000.0, 30000.0, 1, true, 0},
      {2, 10.0, 1LL * kGiB, 2000.0, 20000.0, 1, true, 1},
  };
  auto sel = q.SelectAndPop(waiters, 100.0, 2LL * kGiB);
  ASSERT_TRUE(sel.has_value());
  EXPECT_EQ(sel->waiter_id, 2U);
  EXPECT_TRUE(sel->reordered);
  EXPECT_TRUE(sel->memory_bypass);
  ASSERT_EQ(waiters.size(), 1U);

  std::vector<QueueWaiter> too_big = {
      {1, 0.0, 8LL * kGiB, 5000.0, 30000.0, 1, true, 0},
      {2, 10.0, 4LL * kGiB, 5000.0, 30000.0, 1, true, 0},
  };
  auto sel_fb = q.PeekNext(too_big, 100.0, 2LL * kGiB);
  ASSERT_TRUE(sel_fb.has_value());
  EXPECT_EQ(sel_fb->waiter_id, 2U);

  std::vector<QueueWaiter> mh = {
      {1, 0.0, 1LL * kGiB, 15.0, 16.0, 1, true, 0},
      {2, 1.0, 1LL * kGiB, 7.0, 17.0, 1, true, 0},
      {3, 2.0, 1LL * kGiB, 7.0, 18.0, 1, true, 0},
  };
  auto sel_mh = q.PeekNext(mh, 0.0, 8LL * kGiB);
  ASSERT_TRUE(sel_mh.has_value());
  EXPECT_EQ(sel_mh->waiter_id, 2U);

  std::vector<QueueWaiter> buckets = {
      {1, 0.0, 1LL * kGiB, 5000.0, 4000.0, 1, true, 1},
      {2, 1.0, 1LL * kGiB, 1000.0, 5000.0, 1, false, 1},
      {3, 2.0, 1LL * kGiB, 2000.0, 8000.0, 1, true, 0},
  };
  auto sel_b0 = q.PeekNext(buckets, 100.0, 8LL * kGiB);
  ASSERT_TRUE(sel_b0.has_value());
  EXPECT_EQ(sel_b0->waiter_id, 3U);

  std::vector<QueueWaiter> aged = {
      {10, 0.0, 1LL * kGiB, 8000.0, 20000.0, 1, false, 0},
      {11, 38000.0, 1LL * kGiB, 1000.0, 58000.0, 1, true, 1},
  };
  auto sel_before = q.PeekNext(aged, 39000.0, 8LL * kGiB);
  ASSERT_TRUE(sel_before.has_value());
  EXPECT_EQ(sel_before->waiter_id, 11U);
  EXPECT_FALSE(sel_before->starvation_promoted);

  auto sel_after = q.SelectAndPop(aged, 40000.0, 8LL * kGiB);
  ASSERT_TRUE(sel_after.has_value());
  EXPECT_EQ(sel_after->waiter_id, 10U);
  EXPECT_TRUE(sel_after->starvation_promoted);
}

TEST(EdfScheduler, Rfc6298FirstSampleTokenNormAndDeadlineCoalescing) {
  EdfScheduler edf(EdfConfig{101.4, 0});

  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kLayer, 1024), 0.0, 1e-12);
  EXPECT_NEAR(edf.PredictedArStepMs(1), 0.0, 1e-12);
  EXPECT_NEAR(edf.GuardMs(SegmentKind::kLayer), 0.0, 1e-12);

  EXPECT_NEAR(edf.RecordSegmentSample(SegmentKind::kLayer, 10.0, 1024), 10.0, 1e-6);
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kLayer, 2304), 22.5, 1e-6);
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kLayer, 4096), 40.0, 1e-6);

  EXPECT_NEAR(edf.RecordSegmentSample(SegmentKind::kAttn, 3.5, 1024), 3.5, 1e-6);
  EXPECT_NEAR(edf.RecordSegmentSample(SegmentKind::kMlp, 6.5, 1024), 6.5, 1e-6);
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kMlp, 4096), 26.0, 1e-6);

  EXPECT_NEAR(edf.RecordArBatchSample(50.0, 1), 50.0, 1e-6);
  EXPECT_NEAR(edf.RecordArBatchSample(62.0, 4), 62.0, 1e-6);
  EXPECT_NEAR(edf.PredictedArStepMs(2), 54.0, 1e-6);

  for (int i = 0; i < 8; ++i) {
    edf.RecordSegmentSample(SegmentKind::kLayer, (i % 2 == 0) ? 12.0 : 8.0, 1024);
  }
  const double grd = edf.GuardMs(SegmentKind::kLayer);
  EXPECT_GT(grd, 1.0);
  EXPECT_LT(grd, 25.0);

  EdfScheduler clean(EdfConfig{101.4, 0});
  clean.RecordSegmentSample(SegmentKind::kLayer, 10.0, 1024);
  clean.RecordSegmentSample(SegmentKind::kAttn, 3.5, 1024);
  clean.RecordSegmentSample(SegmentKind::kMlp, 6.5, 1024);
  clean.RecordArBatchSample(50.0, 1);
  clean.RecordArBatchSample(62.0, 4);
  EXPECT_TRUE(clean.IsFeasible(40.0, 101.4, 1, SegmentKind::kLayer));
  EXPECT_FALSE(clean.IsFeasible(40.0, 88.0, 1, SegmentKind::kLayer));
  EXPECT_TRUE(clean.IsFeasible(26.0, 88.0, 1, SegmentKind::kMlp));

  EXPECT_EQ(clean.AnalyticalMaxBatch(-1.0, 0), 13);
  EXPECT_EQ(clean.AnalyticalMaxBatch(-1.0, 5), 5);
  EdfScheduler no_coal(EdfConfig{101.4, 1});
  no_coal.RecordArBatchSample(50.0, 1);
  EXPECT_EQ(no_coal.AnalyticalMaxBatch(-1.0, 0), 1);

  const double now_s = 10.0;
  EXPECT_FALSE(clean.ShouldYield(now_s, now_s + 0.080, SegmentKind::kMlp, 4096, 1));
  EXPECT_TRUE(clean.ShouldYield(now_s, now_s + 0.075, SegmentKind::kMlp, 4096, 1));

  const double deadlines[3] = {10.060, 10.120, 10.250};
  const double slos[3] = {101.4, 101.4, 300.0};
  std::vector<size_t> due;
  std::vector<size_t> deferred;
  clean.SelectMicrobatch(now_s, deadlines, slos, 3, 0, &due, &deferred);
  ASSERT_EQ(due.size(), 2U);
  EXPECT_EQ(due[0], 0U);
  EXPECT_EQ(due[1], 1U);
  ASSERT_EQ(deferred.size(), 1U);
  EXPECT_EQ(deferred[0], 2U);

  const double tight_dl[2] = {10.051, 10.060};
  const double tight_slos[2] = {101.4, 101.4};
  clean.SelectMicrobatch(now_s, tight_dl, tight_slos, 2, 0, &due, &deferred);
  ASSERT_EQ(due.size(), 1U);
  EXPECT_EQ(due[0], 0U);

  clean.RecordPrefillSample(20.0, 100);
  EXPECT_TRUE(clean.ShouldAdmitPrefill(now_s, now_s + 0.250, 100, now_s + 0.100, 1));
  EXPECT_FALSE(clean.ShouldAdmitPrefill(now_s, now_s + 0.250, 400, now_s + 0.100, 1));
  EXPECT_TRUE(clean.ShouldAdmitPrefill(now_s, now_s + 0.090, 400, now_s + 0.100, 1));
}

}  // namespace

#if !defined(CROSSFADE_USE_GTEST)
int main() { return RunAllCrossfadeTests(); }
#endif
