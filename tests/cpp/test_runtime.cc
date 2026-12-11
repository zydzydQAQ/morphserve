// Copyright 2026 Crossfade Authors.
// Interface & fault-injection tests for `libcrossfade_runtime.so` (zero
// white-box friend structs; tests cross the `PageBackend` and C ABI seams).

#include "numa_mirror.h"
#include "page_backend.h"
#include "peer_transport.h"
#include "runtime_c_api.h"
#include "test_harness.h"
#include "tripool_vmm.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace crossfade::runtime;

VmmConfig MakeTestVmmConfig(size_t super_mib = 256, size_t fine_mib = 32,
                            size_t super_handle_mib = 16,
                            bool allow_overflow = false,
                            bool materialize = true) {
  VmmConfig cfg;
  cfg.device = 0;
  cfg.super_pool_mib = super_mib;
  cfg.fine_kv_pool_mib = fine_mib;
  cfg.super_handle_mib = super_handle_mib;
  cfg.transient_va_gib = 1;
  cfg.allow_overflow = allow_overflow;
  cfg.simulated = true;
  cfg.materialize_sim_va = materialize;
  return cfg;
}

// Reusable seam adapter for fault injection without duplicating 25 virtuals.
class ForwardingPageBackend : public PageBackend {
 public:
  explicit ForwardingPageBackend(std::unique_ptr<PageBackend> inner)
      : inner_(std::move(inner)) {}

  bool IsSimulated() const noexcept override { return inner_->IsSimulated(); }
  int Device() const noexcept override { return inner_->Device(); }
  size_t MinGranularityBytes() const noexcept override {
    return inner_->MinGranularityBytes();
  }
  uint64_t DriverFreeOverflowBytes() const noexcept override {
    return inner_->DriverFreeOverflowBytes();
  }
  Status EnsureContext() override { return inner_->EnsureContext(); }
  Status SyncContext() override { return inner_->SyncContext(); }
  Status ReserveVa(size_t b, size_t a, uint64_t* va) override {
    return inner_->ReserveVa(b, a, va);
  }
  void FreeVa(uint64_t va, size_t b) noexcept override { inner_->FreeVa(va, b); }
  Status CreatePhysHandle(size_t b, uint64_t* h) override {
    if (fail_create_after_ >= 0 && created_++ >= fail_create_after_) {
      return Status::Oom("injected CreatePhysHandle OOM");
    }
    return inner_->CreatePhysHandle(b, h);
  }
  void ReleasePhysHandle(uint64_t h, size_t b) noexcept override {
    inner_->ReleasePhysHandle(h, b);
  }
  Status MapRange(uint64_t va, size_t b, uint64_t h, bool host) override {
    return inner_->MapRange(va, b, h, host);
  }
  Status UnmapRange(uint64_t va, size_t b, bool host) override {
    return inner_->UnmapRange(va, b, host);
  }
  Status SetAccessRw(uint64_t va, size_t b, bool host) override {
    return inner_->SetAccessRw(va, b, host);
  }
  Status CreateStream(bool hp, void** s) override {
    return inner_->CreateStream(hp, s);
  }
  void DestroyStream(void* s) noexcept override { inner_->DestroyStream(s); }
  Status SyncStream(void* s) override { return inner_->SyncStream(s); }
  Status CreateEvent(void** e) override { return inner_->CreateEvent(e); }
  void DestroyEvent(void* e) noexcept override { inner_->DestroyEvent(e); }
  Status RecordEvent(void* e, void* s) override { return inner_->RecordEvent(e, s); }
  Status StreamWaitEvent(void* s, void* e) override {
    return inner_->StreamWaitEvent(s, e);
  }
  Status SyncEvent(void* e) override {
    if (sync_event_delay_ms_ > 0) {
      sync_event_entered_.store(true, std::memory_order_release);
      std::this_thread::sleep_for(std::chrono::milliseconds(sync_event_delay_ms_));
    }
    return inner_->SyncEvent(e);
  }
  Status AllocHostPinned(size_t b, void** p) override {
    return inner_->AllocHostPinned(b, p);
  }
  void FreeHostPinned(void* p) noexcept override { inner_->FreeHostPinned(p); }
  Status MemcpyH2dAsync(uint64_t va, const void* src, size_t b,
                        void* s) override {
    return inner_->MemcpyH2dAsync(va, src, b, s);
  }
  Status MemcpyD2hAsync(void* dst, uint64_t va, size_t b, void* s) override {
    return inner_->MemcpyD2hAsync(dst, va, b, s);
  }

  void SetFailCreateAfter(int limit) { fail_create_after_ = limit; }
  void SetSyncEventDelayMs(int ms) { sync_event_delay_ms_ = ms; }
  bool SyncEventEntered() const {
    return sync_event_entered_.load(std::memory_order_acquire);
  }

 private:
  std::unique_ptr<PageBackend> inner_;
  int fail_create_after_ = -1;
  int created_ = 0;
  int sync_event_delay_ms_ = 0;
  std::atomic<bool> sync_event_entered_{false};
};

TEST(TriPoolVmm, CarveCoalesceAndScopedTransient) {
  std::shared_ptr<TriPoolVMM> vmm;
  ASSERT_TRUE(TriPoolVMM::Create(MakeTestVmmConfig(64, 4, 16, false, true), &vmm)
                  .ok());

  const uint64_t sid = vmm->KvSessionCreate();
  int32_t rid = -1;
  ASSERT_TRUE(vmm->KvRegionAlloc(64ULL << 20, sid, &rid).ok());
  uint64_t va = 0;
  // Exceeds 4 MiB fine pool (carves 2 super-handles = 16 fine pages) -> online coalesce on free.
  ASSERT_TRUE(vmm->KvRegionEnsure(rid, 36ULL << 20, nullptr, &va).ok());
  EXPECT_NE(va, 0U);
  const auto st1 = vmm->GetStats();
  EXPECT_GE(st1.super_to_fine_carves, 2U);
  EXPECT_EQ(st1.kv_mapped_pages, 18U);

  // Scoped transient allocation + automatic bulk unmap on scope exit.
  vmm->ScopeBegin();
  void* tptr = nullptr;
  ASSERT_TRUE(vmm->TransientAlloc(8ULL << 20, nullptr, &tptr).ok());
  EXPECT_NE(tptr, nullptr);
  EXPECT_EQ(vmm->GetStats().transient_live_allocs, 1U);
  vmm->TransientFree(tptr, 8ULL << 20, nullptr);
  ASSERT_TRUE(vmm->ScopeEnd(nullptr).ok());
  EXPECT_EQ(vmm->GetStats().transient_live_allocs, 0U);

  // Free KV region -> automatic 1-super-page hysteresis online coalesce recovers super-handle.
  ASSERT_TRUE(vmm->KvRegionsFreeBatch(&rid, 1, nullptr).ok());
  EXPECT_GE(vmm->GetStats().fine_to_super_coalesces, 1U);
  vmm->KvSessionDestroy(sid);
}

TEST(TriPoolVmm, KvSessionSwapRoundTripPreservesBytes) {
  std::shared_ptr<TriPoolVMM> vmm;
  ASSERT_TRUE(
      TriPoolVMM::Create(MakeTestVmmConfig(32, 8, 16, false, true), &vmm).ok());

  const uint64_t sid = vmm->KvSessionCreate();
  int32_t rid = -1;
  ASSERT_TRUE(vmm->KvRegionAlloc(16ULL << 20, sid, &rid).ok());
  uint64_t va = 0;
  ASSERT_TRUE(vmm->KvRegionEnsure(rid, 4ULL << 20, nullptr, &va).ok());

  // Write known byte pattern into materialized VA.
  auto* ptr = reinterpret_cast<uint8_t*>(va);
  for (size_t i = 0; i < 4096; ++i) ptr[i] = static_cast<uint8_t>((i * 31) & 0xFF);

  ASSERT_TRUE(vmm->KvRegionSwapOutAsync(rid, 4096, nullptr).ok());
  ASSERT_TRUE(vmm->KvFlushSwaps().ok());
  EXPECT_TRUE(vmm->KvRegionIsSwapped(rid));
  EXPECT_TRUE(vmm->KvSessionAnySwapped(sid));

  // Verify direct host swap view carries identical bytes.
  uint64_t host_ptr = 0;
  size_t valid_b = 0;
  ASSERT_TRUE(vmm->KvRegionHostSwapView(rid, &host_ptr, &valid_b).ok());
  EXPECT_EQ(valid_b, 4096U);
  ASSERT_NE(host_ptr, 0U);
  const auto* hbytes = reinterpret_cast<const uint8_t*>(host_ptr);
  for (size_t i = 0; i < 4096; ++i) {
    EXPECT_EQ(hbytes[i], static_cast<uint8_t>((i * 31) & 0xFF));
  }

  // Session mark active restores KV back to VA with bit-exact integrity.
  ASSERT_TRUE(vmm->KvSessionMarkActive(sid, nullptr).ok());
  EXPECT_FALSE(vmm->KvRegionIsSwapped(rid));
  const auto* restored = reinterpret_cast<const uint8_t*>(vmm->KvRegionVa(rid));
  for (size_t i = 0; i < 4096; ++i) {
    EXPECT_EQ(restored[i], static_cast<uint8_t>((i * 31) & 0xFF));
  }
  EXPECT_GE(vmm->GetStats().kv_swap_ins, 1U);
  // Pure demand-driven mark-thinking never eagerly swaps; pure LRU picks oldest thinking session first.
  const uint64_t sid_old = vmm->KvSessionCreate();
  const uint64_t sid_new = vmm->KvSessionCreate();
  int32_t rid_old = -1;
  int32_t rid_new = -1;
  ASSERT_TRUE(vmm->KvRegionAlloc(8ULL << 20, sid_old, &rid_old).ok());
  ASSERT_TRUE(vmm->KvRegionAlloc(8ULL << 20, sid_new, &rid_new).ok());
  uint64_t va_tmp = 0;
  ASSERT_TRUE(vmm->KvRegionEnsure(rid_old, 2ULL << 20, nullptr, &va_tmp).ok());
  ASSERT_TRUE(vmm->KvRegionEnsure(rid_new, 2ULL << 20, nullptr, &va_tmp).ok());
  const size_t vb = 2ULL << 20;
  vmm->KvSessionMarkThinking(sid_old, &rid_old, &vb, 1, nullptr);
  vmm->KvSessionMarkThinking(sid_new, &rid_new, &vb, 1, nullptr);
  EXPECT_FALSE(vmm->KvSessionAnySwapped(sid_old));
  EXPECT_FALSE(vmm->KvSessionAnySwapped(sid_new));
  EXPECT_EQ(vmm->ReclaimThinkingKv(2ULL << 20, true, nullptr, 0, nullptr), 2ULL << 20);
  EXPECT_TRUE(vmm->KvSessionAnySwapped(sid_old));
  EXPECT_FALSE(vmm->KvSessionAnySwapped(sid_new));
  ASSERT_TRUE(vmm->KvRegionsFreeBatch(&rid_old, 1, nullptr).ok());
  ASSERT_TRUE(vmm->KvRegionsFreeBatch(&rid_new, 1, nullptr).ok());
  vmm->KvSessionDestroy(sid_old);
  vmm->KvSessionDestroy(sid_new);

  ASSERT_TRUE(vmm->KvRegionsFreeBatch(&rid, 1, nullptr).ok());
  vmm->KvSessionDestroy(sid);
}

TEST(TriPoolVmm, ExpertDropCleanEvictionAndFaultRollback) {
  // 1. Variable-stride expert bank + Drop-Clean eviction under transient pressure.
  std::shared_ptr<TriPoolVMM> vmm;
  ASSERT_TRUE(
      TriPoolVMM::Create(MakeTestVmmConfig(64, 4, 16, false, true), &vmm).ok());

  std::vector<uint8_t> host_mirror(4 * (16ULL << 20), 0x5A);
  const size_t strides_mib[4] = {16, 16, 16, 16};
  int eid = -1;
  ASSERT_TRUE(
      vmm->ExpertRegister(4, strides_mib, host_mirror.data(), host_mirror.size(), &eid)
          .ok());
  ASSERT_TRUE(vmm->ExpertLoadSync(eid, 0, 4).ok());
  EXPECT_EQ(vmm->ExpertResidentCount(eid), 4);
  const auto* l0 = reinterpret_cast<const uint8_t*>(vmm->ExpertLayerVa(eid, 0));
  EXPECT_EQ(l0[0], 0x5A);

  // Transient scope borrows handles via Drop-Clean tail eviction.
  vmm->ScopeBegin();
  void* tptr = nullptr;
  ASSERT_TRUE(vmm->TransientAlloc(32ULL << 20, nullptr, &tptr).ok());
  EXPECT_LT(vmm->ExpertResidentCount(eid), 4);
  EXPECT_GE(vmm->GetStats().expert_evictions_transient, 1U);
  vmm->TransientFree(tptr, 32ULL << 20, nullptr);
  ASSERT_TRUE(vmm->ScopeEnd(nullptr).ok());

  // Async prefetch reloads evicted tail layers cleanly.
  ASSERT_TRUE(vmm->ExpertPrefetchAsync(eid, 0, 4).ok());
  ASSERT_TRUE(vmm->ExpertSyncH2d(eid).ok());
  EXPECT_EQ(vmm->ExpertResidentCount(eid), 4);

  // 2. Fault injection across PageBackend seam confirms clean OOM status.
  auto raw = std::make_unique<HostMmapPageAdapter>(0, 2ULL << 20, false);
  auto fault = std::make_unique<ForwardingPageBackend>(std::move(raw));
  fault->SetFailCreateAfter(2);  // Fails during 4-super-handle init.
  std::shared_ptr<TriPoolVMM> bad_vmm;
  Status st = TriPoolVMM::CreateWithBackend(
      MakeTestVmmConfig(64, 4, 16, false, false), std::move(fault), &bad_vmm);
  EXPECT_TRUE(st.is_oom());
}

TEST(RuntimeTransport, NumaMirrorH2dLockAndPeerTransports) {
  // NumaMirror memfd creation + cross-process /proc/pid/fd attach.
  const std::string payload = "crossfade-v2-mirror-payload";
  std::unique_ptr<NumaMirror> m1;
  ASSERT_TRUE(NumaMirror::Create(4096, 0, "cf_test_mirror", payload.data(),
                                 payload.size(), &m1)
                  .ok());
  const MirrorInfo info1 = m1->Info();
  EXPECT_GE(info1.fd, 0);
  EXPECT_TRUE(m1->PinCuda(/*simulated=*/true).ok());

  std::unique_ptr<NumaMirror> m2;
  ASSERT_TRUE(NumaMirror::AttachProcFd(static_cast<int>(::getpid()), info1.fd,
                                       4096, 0, &m2)
                  .ok());
  EXPECT_EQ(m2->Info().inode, info1.inode);
  std::string read_back(payload.size(), '\0');
  ASSERT_TRUE(m2->Read(0, read_back.data(), read_back.size()).ok());
  EXPECT_EQ(read_back, payload);

  // H2dLock POSIX flock acquire & release.
  H2dLock h2d_lock({{0, 0}, {1, 0}}, 1, "/tmp/cf_test_h2d_locks");
  int fd = -1;
  int gid = -1;
  ASSERT_TRUE(h2d_lock.AcquireFlock(0, &fd, &gid).ok());
  EXPECT_GE(fd, 0);
  EXPECT_EQ(gid, 0);
  H2dLock::ReleaseFlock(fd);

  // InMemoryPeerBus round-trip.
  auto bus = std::make_shared<InMemoryPeerBus>(2);
  std::unique_ptr<PeerTransport> e0;
  std::unique_ptr<PeerTransport> e1;
  ASSERT_TRUE(bus->CreateEndpoint(0, &e0).ok());
  ASSERT_TRUE(bus->CreateEndpoint(1, &e1).ok());
  double ms = 0.0;
  size_t got = 0;
  ASSERT_TRUE(e0->SendBytes(payload.data(), payload.size(), 1, nullptr, true, &ms)
                  .ok());
  std::string inmem_rx(payload.size(), '\0');
  ASSERT_TRUE(
      e1->RecvBytes(inmem_rx.data(), inmem_rx.size(), 0, nullptr, true, &got, &ms)
          .ok());
  EXPECT_EQ(got, payload.size());
  EXPECT_EQ(inmem_rx, payload);

  // TcpPeerAdapter loopback round-trip.
  std::unique_ptr<PeerTransport> t0;
  std::unique_ptr<PeerTransport> t1;
  ASSERT_TRUE(TcpPeerAdapter::Create(0, 2, "127.0.0.1", &t0).ok());
  ASSERT_TRUE(TcpPeerAdapter::Create(1, 2, "127.0.0.1", &t1).ok());
  ASSERT_TRUE(t0->SetPeerEndpoint(1, "127.0.0.1", t1->BoundPort()).ok());
  ASSERT_TRUE(t1->SetPeerEndpoint(0, "127.0.0.1", t0->BoundPort()).ok());
  std::string tcp_rx(payload.size(), '\0');
  std::thread sender([&] {
    double sms = 0.0;
    EXPECT_TRUE(
        t0->SendBytes(payload.data(), payload.size(), 1, nullptr, true, &sms)
            .ok());
  });
  ASSERT_TRUE(
      t1->RecvBytes(tcp_rx.data(), tcp_rx.size(), 0, nullptr, true, &got, &ms)
          .ok());
  sender.join();
  EXPECT_EQ(tcp_rx, payload);
  t0->Close();
  t1->Close();
}

TEST(RuntimeCApi, BinaryAbiErrorCodesAndHandles) {
  CfVmmConfigC cfg{0, 64, 8, 16, 1, 0, 1, 1, 0};
  cf_vmm_t* vmm = cf_vmm_create(&cfg);
  ASSERT_TRUE(vmm != nullptr);

  CfVmmStatsC st{};
  cf_vmm_get_stats(vmm, &st);
  EXPECT_EQ(st.pool_total_bytes, (64ULL + 8ULL) << 20);
  // Shrinking max_pool_bytes immediately releases idle base handles to respect calibrated quota.
  cf_vmm_set_max_pool_bytes(vmm, 48ULL << 20);
  cf_vmm_get_stats(vmm, &st);
  EXPECT_LE(st.pool_total_bytes, 48ULL << 20);

  // Invalid region ID reports CF_ERR_INVALID_ARG via TLS.
  EXPECT_EQ(cf_vmm_kv_region_ensure(vmm, 999, 4096, nullptr), 0U);
  EXPECT_EQ(cf_last_error_code(), CF_ERR_INVALID_ARG);

  cf_vmm_destroy(vmm);
}

TEST(TriPoolVmm, HardeningOverflowBudgetAndConcurrentShutdown) {
  // 1. ReleaseFreeOverflow is a no-op when allow_overflow=false, and
  // KvFreeBytes(for_dit=true) deducts missing evicted expert bytes.
  {
    std::shared_ptr<TriPoolVMM> vmm;
    ASSERT_TRUE(
        TriPoolVMM::Create(MakeTestVmmConfig(64, 8, 16, false, true), &vmm).ok());
    EXPECT_EQ(vmm->ReleaseFreeOverflow(16ULL << 20), 0U);

    std::vector<uint8_t> mirror(4 * (16ULL << 20), 0x3C);
    const size_t strides_mib[4] = {16, 16, 16, 16};
    int eid = -1;
    ASSERT_TRUE(
        vmm->ExpertRegister(4, strides_mib, mirror.data(), mirror.size(), &eid)
            .ok());
    const uint64_t ar_free = vmm->KvFreeBytes(/*for_dit=*/false, 0);
    const uint64_t dit_free = vmm->KvFreeBytes(/*for_dit=*/true, 0);
    EXPECT_GT(ar_free, dit_free);

    // SetMaxPoolBytes shrinks even resident unpinned tail experts cleanly.
    ASSERT_TRUE(vmm->ExpertLoadSync(eid, 0, 4).ok());
    EXPECT_EQ(vmm->ExpertResidentCount(eid), 4);
    vmm->SetMaxPoolBytes(40ULL << 20);
    EXPECT_LE(vmm->GetStats().pool_total_bytes, 40ULL << 20);
    EXPECT_LT(vmm->ExpertResidentCount(eid), 4);

    // GetStats reports 0 after explicit Shutdown().
    ASSERT_TRUE(vmm->Shutdown().ok());
    const auto post_st = vmm->GetStats();
    EXPECT_EQ(post_st.pool_total_bytes, 0U);
    EXPECT_EQ(post_st.pool_free_bytes, 0U);
    EXPECT_EQ(post_st.kv_free_bytes, 0U);
  }

  // 2. KvRegionEnsure restores a swapped region and clears swapped flags.
  {
    std::shared_ptr<TriPoolVMM> vmm;
    ASSERT_TRUE(
        TriPoolVMM::Create(MakeTestVmmConfig(32, 8, 16, false, true), &vmm).ok());
    const uint64_t sid = vmm->KvSessionCreate();
    int32_t rid = -1;
    ASSERT_TRUE(vmm->KvRegionAlloc(16ULL << 20, sid, &rid).ok());
    uint64_t va = 0;
    ASSERT_TRUE(vmm->KvRegionEnsure(rid, 2ULL << 20, nullptr, &va).ok());
    auto* p = reinterpret_cast<uint8_t*>(va);
    p[0] = 0xAB;
    p[1023] = 0xCD;
    ASSERT_TRUE(vmm->KvRegionSwapOutAsync(rid, 1024, nullptr).ok());
    ASSERT_TRUE(vmm->KvFlushSwaps().ok());
    EXPECT_TRUE(vmm->KvRegionIsSwapped(rid));
    EXPECT_TRUE(vmm->KvSessionAnySwapped(sid));
    uint64_t va2 = 0;
    ASSERT_TRUE(vmm->KvRegionEnsure(rid, 2ULL << 20, nullptr, &va2).ok());
    EXPECT_FALSE(vmm->KvRegionIsSwapped(rid));
    EXPECT_FALSE(vmm->KvSessionAnySwapped(sid));
    const auto* p2 = reinterpret_cast<const uint8_t*>(va2);
    EXPECT_EQ(p2[0], 0xAB);
    EXPECT_EQ(p2[1023], 0xCD);
    ASSERT_TRUE(vmm->KvRegionsFreeBatch(&rid, 1, nullptr).ok());
    vmm->KvSessionDestroy(sid);
  }

  // 3. Concurrent ExpertSyncH2d vs Shutdown must wait cleanly without UAF.
  {
    auto raw = std::make_unique<HostMmapPageAdapter>(0, 2ULL << 20, true);
    auto fault = std::make_unique<ForwardingPageBackend>(std::move(raw));
    auto* fault_ptr = fault.get();
    std::shared_ptr<TriPoolVMM> vmm;
    ASSERT_TRUE(TriPoolVMM::CreateWithBackend(
                    MakeTestVmmConfig(64, 4, 16, false, true), std::move(fault),
                    &vmm)
                    .ok());

    std::vector<uint8_t> mirror(2 * (16ULL << 20), 0x7E);
    const size_t strides_mib[2] = {16, 16};
    int eid = -1;
    ASSERT_TRUE(
        vmm->ExpertRegister(2, strides_mib, mirror.data(), mirror.size(), &eid)
            .ok());
    ASSERT_TRUE(vmm->ExpertPrefetchAsync(eid, 0, 2).ok());

    fault_ptr->SetSyncEventDelayMs(60);
    Status sync_st;
    std::thread sync_th([&]() { sync_st = vmm->ExpertSyncH2d(eid); });
    while (!fault_ptr->SyncEventEntered()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ASSERT_TRUE(vmm->Shutdown().ok());
    sync_th.join();
    EXPECT_TRUE(sync_st.ok());
  }
}

}  // namespace

#if !defined(CROSSFADE_USE_GTEST)
int main() { return RunAllCrossfadeTests(); }
#endif
