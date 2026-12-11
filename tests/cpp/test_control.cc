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
      16, 8, 10.6, 9.55, 1.12, 12.32, 11.07, 3.0, 8.0, 19.67, 9.98, 1.12);
  EXPECT_EQ(topo.Tier(0, 0), FabricTier::kSelf);
  EXPECT_EQ(topo.Tier(0, 3), FabricTier::kIntraHalf);
  EXPECT_EQ(topo.Tier(0, 5), FabricTier::kInterSocket);
  EXPECT_EQ(topo.Tier(0, 8), FabricTier::kInterNode);
  EXPECT_NEAR(topo.HandoffMs(0, 1), 3.0, 1e-6);
  EXPECT_NEAR(topo.HandoffMs(0, 8), 8.0, 1e-6);
  EXPECT_NEAR(topo.EffectiveH2dGbps(0, 1), 11.07, 1e-6);
  EXPECT_NEAR(topo.EffectiveH2dGbps(0, 2), 5.535, 1e-3);
  // Aggregate P2P cap vs single-pair bandwidth: 2 intra-half flows share 19.67 GB/s -> 9.835 GB/s.
  EXPECT_NEAR(topo.EffectiveP2pGbps(0, 1, 1, 1, 1), 10.6, 1e-6);
  EXPECT_NEAR(topo.EffectiveP2pGbps(0, 1, 2, 1, 1), 9.835, 1e-3);
  EXPECT_NEAR(topo.EffectiveP2pGbps(0, 8, 1, 1, 2), 0.56, 1e-3);
  // No artificial 0.5 GB/s floor on slow links.
  const auto slow = ClusterTopology::FromMeasurements(
      4, 2, 0.2, 0.2, 0.1, 0.2, 0.2, 1.0, 5.0);
  EXPECT_NEAR(slow.EffectiveP2pGbps(0, 2, 1, 1, 1), 0.1, 1e-6);
  EXPECT_NEAR(slow.EffectiveP2pGbps(0, 2, 1, 1, 2), 0.05, 1e-6);

  // Eq. (3) pure analytical flow-shop recurrence (eta === 1.0, zero LUTs).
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
  // Zero-knob physical TDM stretch: feasible regime vs saturated regime vs unobserved.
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
  alphas[0] = 0.0;  // Cold source GPU 0; warm peers 1..15.
  std::vector<int64_t> kv_free(16, 8LL * kGiB);
  router.InitWorkers(alphas, kv_free);

  // Small KV (16 MiB) on cold GPU 0 prefers Path A state_ship to intra-half peer.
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
  // 24 MiB bridge ships cross-node (~30 ms < ~250 ms morph), whereas 1.5 GiB KV
  // stays local (~1446 ms > ~905 ms morph).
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

  // Live physical-domain P2P contention flips medium KV (512 MiB) from Path A to Path B.
  TransitionRequest mid_kv_req = heavy_kv_req;
  mid_kv_req.kv_bytes = 512LL * kMiB;
  mid_kv_req.est_dit_ms = 0.0;   // Probe without mutating queue wait.
  mid_kv_req.now_ms = 2000.0;    // After heavy_kv_req's H2D slot finishes.
  RouteDecision mid_free;
  ASSERT_TRUE(router.PlanTransition(mid_kv_req, &mid_free));
  EXPECT_EQ(mid_free.path, RoutePath::kStateShip);
  EXPECT_EQ(mid_free.dst_gpu, 8);
  router.ReleaseKv(8, mid_free.reserved_kv_bytes);

  router.BeginP2pTransfer(1, 9);  // Active inter-node flow halves effective NIC BW to 0.56 GB/s.
  EXPECT_EQ(router.ActiveP2pCount(0, 8), 1);
  RouteDecision mid_contended;
  ASSERT_TRUE(router.PlanTransition(mid_kv_req, &mid_contended));
  EXPECT_EQ(mid_contended.path, RoutePath::kInPlaceMorph);
  EXPECT_EQ(mid_contended.dst_gpu, 0);
  router.EndP2pTransfer(1, 9);
  EXPECT_EQ(router.ActiveP2pCount(0, 8), 0);

  // `use_live_contention = false` ablation ignores live in-flight contention (static 1-pair BW).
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

  // Online RFC 6298 cuMemMap estimator: starts at 0.0, first-sample init, alpha=1/8 update.
  EXPECT_NEAR(router.EstimatedFullMapMs(), 0.0, 1e-12);
  router.RecordMapSample(5.5, 0.5);
  EXPECT_NEAR(router.EstimatedFullMapMs(), 11.0, 1e-6);
  router.RecordMapSample(19.0, 1.0);
  EXPECT_NEAR(router.EstimatedFullMapMs(), 12.0, 1e-6);

  // Continuous alpha & exact queue_wait_ms <= 0.0 placement (no 0.01/0.50/1.0/1024 cliffs).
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
  // Continuous alpha ascending picks GPU 1 (alpha=0.20 < 0.40).
  EXPECT_EQ(cont_router.SelectInitialGpu(ar_req), 1);

  InitialPlaceRequest cot_req = ar_req;
  cot_req.modality = ModalityPlan::kCotThenDit;
  // Continuous 1 - alpha ascending picks GPU 3 (alpha=0.85 > 0.60).
  EXPECT_EQ(cont_router.SelectInitialGpu(cot_req), 3);

  // Continuous active_dit_height ordering under preemption: 512 < 768 < 1024.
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
      // Heavy cross-node KV (1.5 GiB -> ~1446 ms ship) with 1000 ms wait: negative gain.
      {1, 0, 0, 1000.0, 1536LL * kMiB, 1536LL * kMiB, 12446LL * kMiB, 287.0, 28,
       512, CptgArch::kTightMot, ModelFamily::kBagel},
      // Compact cross-node bridge (1 MiB -> ~9 ms ship) with 5000 ms wait: ~4991 ms gain.
      {2, 0, 0, 5000.0, 64LL * kMiB, 1LL * kMiB, 4096LL * kMiB, 200.0, 20, 512,
       CptgArch::kBridgeMllmDit, ModelFamily::kInternVlU},
  };
  EXPECT_EQ(router.SelectWorkSteal(/*idle_gpu=*/8, 0.0, cands), 1);
}

TEST(GpuWaitQueue, MemoryBypassMooreHodgsonBucketsAndSelfScaledOverdue) {
  GpuWaitQueue q(QueuePolicy{QueueMode::kMemorySlack});

  // 1. 0-OOM memory-fit bypass.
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

  // 2. Deadlock-free fallback when NO waiter fits live_free_mem_bytes (smallest footprint wins).
  std::vector<QueueWaiter> too_big = {
      {1, 0.0, 8LL * kGiB, 5000.0, 30000.0, 1, true, 0},
      {2, 10.0, 4LL * kGiB, 5000.0, 30000.0, 1, true, 0},
  };
  auto sel_fb = q.PeekNext(too_big, 100.0, 2LL * kGiB);
  ASSERT_TRUE(sel_fb.has_value());
  EXPECT_EQ(sel_fb->waiter_id, 2U);

  // 3. Exact Moore-Hodgson (1968): Job 1 (p=15, d=16) has earliest deadline,
  // but Jobs 2 (p=7, d=17) & 3 (p=7, d=18) can BOTH finish on time (7+7=14<=18).
  // Moore-Hodgson evicts Job 1 and dispatches Job 2 (maximizing 1 || sum U_j).
  std::vector<QueueWaiter> mh = {
      {1, 0.0, 1LL * kGiB, 15.0, 16.0, 1, true, 0},
      {2, 1.0, 1LL * kGiB, 7.0, 17.0, 1, true, 0},
      {3, 2.0, 1LL * kGiB, 7.0, 18.0, 1, true, 0},
  };
  auto sel_mh = q.PeekNext(mh, 0.0, 8LL * kGiB);
  ASSERT_TRUE(sel_mh.has_value());
  EXPECT_EQ(sel_mh->waiter_id, 2U);

  // 4. Bucket 0 (intact session) beats Bucket 1 (broken session), which beats Bucket 2 (late).
  std::vector<QueueWaiter> buckets = {
      {1, 0.0, 1LL * kGiB, 5000.0, 4000.0, 1, true, 1},   // Bucket 2 (late: 100+5000 > 4000)
      {2, 1.0, 1LL * kGiB, 1000.0, 5000.0, 1, false, 1},  // Bucket 1 (feasible, broken session)
      {3, 2.0, 1LL * kGiB, 2000.0, 8000.0, 1, true, 0},   // Bucket 0 (feasible, intact session)
  };
  auto sel_b0 = q.PeekNext(buckets, 100.0, 8LL * kGiB);
  ASSERT_TRUE(sel_b0.has_value());
  EXPECT_EQ(sel_b0->waiter_id, 3U);

  // 5. Dimensionless self-scaled overdue anti-starvation (t_now - d_j >= d_j - e_j):
  // Job 10 has e=0, d=20000 -> budget=20000 -> promotes at t_now >= 40000, not before.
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

  // Zero hardcoded priors before any real sample is observed.
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kLayer, 1024), 0.0, 1e-12);
  EXPECT_NEAR(edf.PredictedArStepMs(1), 0.0, 1e-12);
  EXPECT_NEAR(edf.GuardMs(SegmentKind::kLayer), 0.0, 1e-12);

  // First-sample initialization + token-normalized scaling across unseen 768^2 and 1024^2.
  EXPECT_NEAR(edf.RecordSegmentSample(SegmentKind::kLayer, 10.0, 1024), 10.0, 1e-6);
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kLayer, 2304), 22.5, 1e-6);  // 768^2 = 2.25x
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kLayer, 4096), 40.0, 1e-6);  // 1024^2 = 4.0x

  // Separate Attn / MLP sublayer segment tracking.
  EXPECT_NEAR(edf.RecordSegmentSample(SegmentKind::kAttn, 3.5, 1024), 3.5, 1e-6);
  EXPECT_NEAR(edf.RecordSegmentSample(SegmentKind::kMlp, 6.5, 1024), 6.5, 1e-6);
  EXPECT_NEAR(edf.PredictedSegmentMs(SegmentKind::kMlp, 4096), 26.0, 1e-6);

  // AR roofline linear estimator: first B=1 initializes a, first B>1 initializes b.
  EXPECT_NEAR(edf.RecordArBatchSample(50.0, 1), 50.0, 1e-6);
  EXPECT_NEAR(edf.RecordArBatchSample(62.0, 4), 62.0, 1e-6);  // b = (62 - 50)/3 = 4.0 ms
  EXPECT_NEAR(edf.PredictedArStepMs(2), 54.0, 1e-6);

  // RFC 6298 guard adapts to observed jitter (alpha=1/8, beta=1/4, K=4).
  for (int i = 0; i < 8; ++i) {
    edf.RecordSegmentSample(SegmentKind::kLayer, (i % 2 == 0) ? 12.0 : 8.0, 1024);
  }
  const double grd = edf.GuardMs(SegmentKind::kLayer);
  EXPECT_GT(grd, 1.0);
  EXPECT_LT(grd, 25.0);

  // Feasibility theorem & latest-safe-boundary yield check.
  EdfScheduler clean(EdfConfig{101.4, 0});
  clean.RecordSegmentSample(SegmentKind::kLayer, 10.0, 1024);
  clean.RecordSegmentSample(SegmentKind::kAttn, 3.5, 1024);
  clean.RecordSegmentSample(SegmentKind::kMlp, 6.5, 1024);
  clean.RecordArBatchSample(50.0, 1);
  clean.RecordArBatchSample(62.0, 4);  // a=50, b=4, sigma=0 -> t_grd=0
  EXPECT_TRUE(clean.IsFeasible(40.0, 101.4, 1, SegmentKind::kLayer));
  EXPECT_FALSE(clean.IsFeasible(40.0, 88.0, 1, SegmentKind::kLayer));
  EXPECT_TRUE(clean.IsFeasible(26.0, 88.0, 1, SegmentKind::kMlp));

  // Analytical B_max = min(1 + floor((101.4 - 50) / 4), hbm_cap, 16) = min(13, 16) = 13.
  EXPECT_EQ(clean.AnalyticalMaxBatch(-1.0, 0), 13);
  EXPECT_EQ(clean.AnalyticalMaxBatch(-1.0, 5), 5);
  EdfScheduler no_coal(EdfConfig{101.4, 1});
  no_coal.RecordArBatchSample(50.0, 1);
  EXPECT_EQ(no_coal.AnalyticalMaxBatch(-1.0, 0), 1);

  // Rule 1: latest safe boundary (1024^2 MLP=26 ms, AR=50 ms -> yield iff slack <= 76 ms).
  const double now_s = 10.0;
  EXPECT_FALSE(clean.ShouldYield(now_s, now_s + 0.080, SegmentKind::kMlp, 4096, 1));
  EXPECT_TRUE(clean.ShouldYield(now_s, now_s + 0.075, SegmentKind::kMlp, 4096, 1));

  // Rule 2: deadline-precedence coalescing (d'_lead = 10.0 + (50 + 101.4)/1000 = 10.1514).
  // Anti-phase same-SLO peer at 10.120 (< 10.1514) coalesces; loose-SLO peer at 10.250 defers.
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

  // Leader protection: if batching (54 ms) breaks feasible solo leader (51 ms slack), reject follower.
  const double tight_dl[2] = {10.051, 10.060};
  const double tight_slos[2] = {101.4, 101.4};
  clean.SelectMicrobatch(now_s, tight_dl, tight_slos, 2, 0, &due, &deferred);
  ASSERT_EQ(due.size(), 1U);
  EXPECT_EQ(due[0], 0U);

  // EDF prefill admission: fits decode laxity (100 - 50 = 50 ms) vs deferred vs earliest overall.
  clean.RecordPrefillSample(20.0, 100);  // 0.2 ms/tok
  EXPECT_TRUE(clean.ShouldAdmitPrefill(now_s, now_s + 0.250, 100, now_s + 0.100, 1));   // 20 <= 50
  EXPECT_FALSE(clean.ShouldAdmitPrefill(now_s, now_s + 0.250, 400, now_s + 0.100, 1));  // 80 > 50
  EXPECT_TRUE(clean.ShouldAdmitPrefill(now_s, now_s + 0.090, 400, now_s + 0.100, 1));   // earliest overall
}

TEST(ControlCApi, BinaryAbiSmokeAndWideNodeHalfGroup) {
  CfTopologyC topo{8, 8, 10.6, 9.55, 1.12, 11.04, 11.04, 3.0, 8.0, 19.67, 9.98, 1.12};
  CfRouterConfigC cfg{0, 1, 1, 1, 1, 1};
  cf_router_t* r = cf_router_create(&topo, &cfg);
  ASSERT_TRUE(r != nullptr);

  const double alphas[8] = {0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const int64_t kv_free[8] = {8LL * kGiB, 8LL * kGiB, 8LL * kGiB, 8LL * kGiB,
                              8LL * kGiB, 8LL * kGiB, 8LL * kGiB, 8LL * kGiB};
  EXPECT_EQ(cf_router_init_workers(r, 8, alphas, kv_free), CF_CTRL_OK);

  cf_router_record_map(r, 6.0, 0.5);
  EXPECT_NEAR(cf_router_estimated_full_map_ms(r), 12.0, 1e-6);
  cf_router_set_ar_tdm(r, 50.0, 4.0, 101.4);
  cf_router_begin_p2p(r, 0, 1);
  cf_router_end_p2p(r, 0, 1);

  CfRouteRequestC req{0, 0, 0, 8LL * kMiB, 0, 12446LL * kMiB, 287.0, 20, 28,
                      512, 5000.0, 0.0};
  CfRouteDecisionC dec{};
  EXPECT_EQ(cf_router_plan_transition(r, &req, 0, nullptr, nullptr, &dec),
            CF_CTRL_OK);
  EXPECT_EQ(dec.path, 1);  // state_ship
  EXPECT_NE(dec.dst_gpu, 0);
  cf_router_destroy(r);

  cf_edf_t* edf = cf_edf_create(101.4, 0);
  ASSERT_TRUE(edf != nullptr);
  EXPECT_NEAR(cf_edf_record_segment(edf, 0, 10.0, 1024), 10.0, 1e-6);
  EXPECT_NEAR(cf_edf_predicted_segment_ms(edf, 0, 2304), 22.5, 1e-6);
  EXPECT_NEAR(cf_edf_record_ar_batch(edf, 50.0, 1), 50.0, 1e-6);
  EXPECT_NEAR(cf_edf_record_ar_batch(edf, 62.0, 4), 62.0, 1e-6);
  EXPECT_EQ(cf_edf_analytical_max_batch(edf, -1.0, 0), 13);
  CfEdfDiagnosticsC diag{};
  cf_edf_get_diagnostics(edf, &diag);
  EXPECT_EQ(diag.seg_init[0], 1);
  EXPECT_EQ(diag.ar_a_init, 1);
  EXPECT_EQ(diag.ar_b_init, 1);
  cf_edf_destroy(edf);

  cf_queue_t* q = cf_queue_create(0);
  ASSERT_TRUE(q != nullptr);
  CfQueueWaiterC ws[2] = {
      {1, 0.0, 4LL * kGiB, 5000.0, 20000.0, 1, 1, 0},
      {2, 5.0, 1LL * kGiB, 1000.0, 15000.0, 1, 1, 1},
  };
  CfQueueSelectionC sel{};
  EXPECT_EQ(cf_queue_select_and_pop(q, ws, 2, 10.0, 2LL * kGiB, &sel),
            CF_CTRL_OK);
  EXPECT_EQ(sel.waiter_id, 2U);
  EXPECT_EQ(sel.memory_bypass, 1);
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
