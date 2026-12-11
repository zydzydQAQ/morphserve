// Copyright 2026 Crossfade Authors.
// pybind11 bindings for the C++17 VMM & Transport Runtime (`crossfade._vmm`),
// plus the two exported C hooks (`cf_alloc`, `cf_free`) loaded directly by
// PyTorch `torch.cuda.CUDAPluggableAllocator(_vmm.__file__, "cf_alloc", "cf_free")`.

#include "crossfade/vmm/common.h"
#include "crossfade/vmm/numa_mirror.h"
#include "crossfade/vmm/page_backend.h"
#include "crossfade/vmm/peer_transport.h"
#include "crossfade/vmm/tripool_vmm.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace crossfade::vmm;

// ==================== PyTorch CUDAPluggableAllocator C Hooks ====================

extern "C" __attribute__((visibility("default"))) void* cf_alloc(
    ssize_t size, int device, void* stream) noexcept {
  try {
    auto inst = TriPoolVMM::ActiveDevice(device);
    if (!inst) return nullptr;
    void* ptr = nullptr;
    const Status st = inst->TransientAlloc(size, stream, &ptr);
    return st.ok() ? ptr : nullptr;
  } catch (...) {
    return nullptr;
  }
}

extern "C" __attribute__((visibility("default"))) void cf_free(
    void* ptr, ssize_t size, int device, void* stream) noexcept {
  try {
    if (auto inst = TriPoolVMM::ActiveDevice(device)) {
      inst->TransientFree(ptr, size, stream);
    }
  } catch (...) {
  }
}

// ==================== pybind11 Module ====================

namespace {

struct VmmOomError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void CheckStatus(const Status& st) {
  if (st.ok()) return;
  switch (st.code()) {
    case StatusCode::kOom:
      throw VmmOomError(st.message());
    case StatusCode::kInvalidArg:
      throw py::value_error(st.message());
    case StatusCode::kRuntime:
    default:
      throw std::runtime_error(st.message());
  }
}

inline void* ToPtr(uint64_t addr) noexcept {
  return reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
}

}  // namespace

PYBIND11_MODULE(_vmm, m) {
  m.doc() = "Crossfade C++17 TriPool-VMM, NumaMirror, H2dLock & PeerTransport";

  py::register_exception<VmmOomError>(m, "VmmOutOfMemoryError", PyExc_MemoryError);

  // --- VmmConfig & VmmStats ---

  py::class_<VmmConfig>(m, "VmmConfig")
      .def(py::init([](int device, size_t super_pool_mib,
                       size_t fine_kv_pool_mib, size_t super_handle_mib,
                       size_t transient_va_gib, bool allow_overflow,
                       bool simulated, bool materialize_sim_va,
                       uint64_t max_pool_bytes) {
             return VmmConfig{device,           super_pool_mib,
                              fine_kv_pool_mib, super_handle_mib,
                              transient_va_gib, allow_overflow,
                              simulated,        materialize_sim_va,
                              max_pool_bytes};
           }),
           py::arg("device") = 0, py::arg("super_pool_mib") = 0,
           py::arg("fine_kv_pool_mib") = 0, py::arg("super_handle_mib") = 64,
           py::arg("transient_va_gib") = 16, py::arg("allow_overflow") = false,
           py::arg("simulated") = false, py::arg("materialize_sim_va") = false,
           py::arg("max_pool_bytes") = 0)
      .def_readwrite("device", &VmmConfig::device)
      .def_readwrite("super_pool_mib", &VmmConfig::super_pool_mib)
      .def_readwrite("fine_kv_pool_mib", &VmmConfig::fine_kv_pool_mib)
      .def_readwrite("super_handle_mib", &VmmConfig::super_handle_mib)
      .def_readwrite("transient_va_gib", &VmmConfig::transient_va_gib)
      .def_readwrite("allow_overflow", &VmmConfig::allow_overflow)
      .def_readwrite("simulated", &VmmConfig::simulated)
      .def_readwrite("materialize_sim_va", &VmmConfig::materialize_sim_va)
      .def_readwrite("max_pool_bytes", &VmmConfig::max_pool_bytes);

  py::class_<VmmStats>(m, "VmmStats")
      .def_readonly("pool_total_bytes", &VmmStats::pool_total_bytes)
      .def_readonly("pool_free_bytes", &VmmStats::pool_free_bytes)
      .def_readonly("kv_free_bytes", &VmmStats::kv_free_bytes)
      .def_readonly("kv_mapped_pages", &VmmStats::kv_mapped_pages)
      .def_readonly("kv_swapped_pages", &VmmStats::kv_swapped_pages)
      .def_readonly("kv_swap_outs", &VmmStats::kv_swap_outs)
      .def_readonly("kv_swap_ins", &VmmStats::kv_swap_ins)
      .def_readonly("kv_swap_d2h_bytes", &VmmStats::kv_swap_d2h_bytes)
      .def_readonly("kv_swap_h2d_bytes", &VmmStats::kv_swap_h2d_bytes)
      .def_readonly("transient_live_allocs", &VmmStats::transient_live_allocs)
      .def_readonly("transient_peak_handles", &VmmStats::transient_peak_handles)
      .def_readonly("expert_resident_layers", &VmmStats::expert_resident_layers)
      .def_readonly("expert_evictions_kv", &VmmStats::expert_evictions_kv)
      .def_readonly("expert_evictions_transient",
                    &VmmStats::expert_evictions_transient)
      .def_readonly("expert_wait_stalls", &VmmStats::expert_wait_stalls)
      .def_readonly("expert_h2d_bytes", &VmmStats::expert_h2d_bytes)
      .def_readonly("super_to_fine_carves", &VmmStats::super_to_fine_carves)
      .def_readonly("fine_to_super_coalesces",
                    &VmmStats::fine_to_super_coalesces)
      .def_readonly("expert_map_ns", &VmmStats::expert_map_ns)
      .def("as_dict", [](const VmmStats& s) {
        py::dict d;
        d["pool_total_bytes"] = s.pool_total_bytes;
        d["pool_free_bytes"] = s.pool_free_bytes;
        d["kv_free_bytes"] = s.kv_free_bytes;
        d["kv_mapped_pages"] = s.kv_mapped_pages;
        d["kv_swapped_pages"] = s.kv_swapped_pages;
        d["kv_swap_outs"] = s.kv_swap_outs;
        d["kv_swap_ins"] = s.kv_swap_ins;
        d["kv_swap_d2h_bytes"] = s.kv_swap_d2h_bytes;
        d["kv_swap_h2d_bytes"] = s.kv_swap_h2d_bytes;
        d["transient_live_allocs"] = s.transient_live_allocs;
        d["transient_peak_handles"] = s.transient_peak_handles;
        d["expert_resident_layers"] = s.expert_resident_layers;
        d["expert_evictions_kv"] = s.expert_evictions_kv;
        d["expert_evictions_transient"] = s.expert_evictions_transient;
        d["expert_wait_stalls"] = s.expert_wait_stalls;
        d["expert_h2d_bytes"] = s.expert_h2d_bytes;
        d["super_to_fine_carves"] = s.super_to_fine_carves;
        d["fine_to_super_coalesces"] = s.fine_to_super_coalesces;
        d["expert_map_ns"] = s.expert_map_ns;
        return d;
      });

  // --- TriPoolVMM ---

  py::class_<TriPoolVMM, std::shared_ptr<TriPoolVMM>>(m, "TriPoolVMM")
      .def_static(
          "create",
          [](const VmmConfig& cfg) {
            std::shared_ptr<TriPoolVMM> inst;
            Status st;
            {
              py::gil_scoped_release rel;
              st = TriPoolVMM::Create(cfg, &inst);
            }
            CheckStatus(st);
            return inst;
          },
          py::arg("cfg"))
      .def(
          "shutdown",
          [](TriPoolVMM& self) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.Shutdown();
            }
            CheckStatus(st);
          })
      .def("stats", &TriPoolVMM::GetStats)
      .def("kv_free_bytes", &TriPoolVMM::KvFreeBytes,
           py::arg("for_dit") = false,
           py::arg("extra_driver_free_bytes") = 0ULL)
      .def("release_free_overflow", &TriPoolVMM::ReleaseFreeOverflow,
           py::arg("target_bytes") = SIZE_MAX,
           py::call_guard<py::gil_scoped_release>())
      .def("set_max_pool_bytes", &TriPoolVMM::SetMaxPoolBytes,
           py::arg("max_pool_bytes"),
           py::call_guard<py::gil_scoped_release>())
      .def("scope_begin", &TriPoolVMM::ScopeBegin)
      .def(
          "scope_end",
          [](TriPoolVMM& self, uint64_t stream) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.ScopeEnd(ToPtr(stream));
            }
            CheckStatus(st);
          },
          py::arg("stream") = 0ULL)
      .def("kv_session_create", &TriPoolVMM::KvSessionCreate)
      .def("kv_session_destroy", &TriPoolVMM::KvSessionDestroy,
           py::arg("session_id"))
      .def("kv_session_set_pinned", &TriPoolVMM::KvSessionSetPinned,
           py::arg("session_id"), py::arg("pinned"))
      .def(
          "kv_session_mark_active",
          [](TriPoolVMM& self, uint64_t session_id, uint64_t stream) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.KvSessionMarkActive(session_id, ToPtr(stream));
            }
            CheckStatus(st);
          },
          py::arg("session_id"), py::arg("stream") = 0ULL)
      .def(
          "kv_session_mark_thinking",
          [](TriPoolVMM& self, uint64_t session_id,
             const std::vector<int32_t>& region_ids,
             const std::vector<size_t>& valid_bytes, uint64_t stream) {
            const size_t n = region_ids.size();
            const size_t* vb =
                (valid_bytes.size() == n && n > 0) ? valid_bytes.data() : nullptr;
            self.KvSessionMarkThinking(session_id,
                                       n > 0 ? region_ids.data() : nullptr, vb,
                                       n, ToPtr(stream));
          },
          py::arg("session_id"),
          py::arg("region_ids") = std::vector<int32_t>{},
          py::arg("valid_bytes") = std::vector<size_t>{},
          py::arg("stream") = 0ULL)
      .def("kv_session_any_swapped", &TriPoolVMM::KvSessionAnySwapped,
           py::arg("session_id"))
      .def(
          "reclaim_thinking_kv",
          [](TriPoolVMM& self, size_t target_bytes, bool sync,
             const std::vector<uint64_t>& exclude_sessions, uint64_t stream) {
            py::gil_scoped_release rel;
            return self.ReclaimThinkingKv(
                target_bytes, sync,
                exclude_sessions.empty() ? nullptr : exclude_sessions.data(),
                exclude_sessions.size(), ToPtr(stream));
          },
          py::arg("target_bytes"), py::arg("sync") = true,
          py::arg("exclude_sessions") = std::vector<uint64_t>{},
          py::arg("stream") = 0ULL)
      .def(
          "kv_region_alloc",
          [](TriPoolVMM& self, size_t max_va_bytes, uint64_t session_id) {
            int32_t rid = -1;
            CheckStatus(self.KvRegionAlloc(max_va_bytes, session_id, &rid));
            return rid;
          },
          py::arg("max_va_bytes"), py::arg("session_id") = 0ULL)
      .def(
          "kv_region_ensure",
          [](TriPoolVMM& self, int32_t region_id, size_t needed_bytes,
             uint64_t stream) {
            uint64_t va = 0;
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.KvRegionEnsure(region_id, needed_bytes, ToPtr(stream),
                                       &va);
            }
            CheckStatus(st);
            return va;
          },
          py::arg("region_id"), py::arg("needed_bytes"),
          py::arg("stream") = 0ULL)
      .def("kv_region_va", &TriPoolVMM::KvRegionVa, py::arg("region_id"))
      .def("kv_region_mapped_bytes", &TriPoolVMM::KvRegionMappedBytes,
           py::arg("region_id"))
      .def(
          "kv_regions_free_batch",
          [](TriPoolVMM& self, const std::vector<int32_t>& region_ids,
             uint64_t stream) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.KvRegionsFreeBatch(
                  region_ids.empty() ? nullptr : region_ids.data(),
                  region_ids.size(), ToPtr(stream));
            }
            CheckStatus(st);
          },
          py::arg("region_ids"), py::arg("stream") = 0ULL)
      .def(
          "kv_region_swap_out_async",
          [](TriPoolVMM& self, int32_t region_id, size_t valid_bytes,
             uint64_t stream) {
            CheckStatus(
                self.KvRegionSwapOutAsync(region_id, valid_bytes, ToPtr(stream)));
          },
          py::arg("region_id"), py::arg("valid_bytes"),
          py::arg("stream") = 0ULL)
      .def("kv_region_is_swapped", &TriPoolVMM::KvRegionIsSwapped,
           py::arg("region_id"))
      .def(
          "kv_region_host_swap_view",
          [](TriPoolVMM& self, int32_t region_id) {
            uint64_t host_ptr = 0;
            size_t valid_bytes = 0;
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.KvRegionHostSwapView(region_id, &host_ptr, &valid_bytes);
            }
            CheckStatus(st);
            return std::make_pair(host_ptr, valid_bytes);
          },
          py::arg("region_id"))
      .def("kv_flush_swaps",
           [](TriPoolVMM& self) {
             Status st;
             {
               py::gil_scoped_release rel;
               st = self.KvFlushSwaps();
             }
             CheckStatus(st);
           })
      .def(
          "expert_register",
          [](TriPoolVMM& self, const std::vector<size_t>& layer_strides_mib,
             uint64_t host_pinned_base, size_t host_bytes) {
            int eid = -1;
            CheckStatus(self.ExpertRegister(
                static_cast<int>(layer_strides_mib.size()),
                layer_strides_mib.empty() ? nullptr : layer_strides_mib.data(),
                ToPtr(host_pinned_base), host_bytes, &eid));
            return eid;
          },
          py::arg("layer_strides_mib"), py::arg("host_pinned_base") = 0ULL,
          py::arg("host_bytes") = 0U)
      .def("expert_layer_va", &TriPoolVMM::ExpertLayerVa, py::arg("expert_id"),
           py::arg("layer_idx"))
      .def("expert_layer_stride_bytes", &TriPoolVMM::ExpertLayerStrideBytes,
           py::arg("expert_id"), py::arg("layer_idx"))
      .def(
          "expert_set_pinned",
          [](TriPoolVMM& self, int expert_id, bool pinned) {
            CheckStatus(self.ExpertSetPinned(expert_id, pinned));
          },
          py::arg("expert_id"), py::arg("pinned"))
      .def(
          "expert_set_host_mirror",
          [](TriPoolVMM& self, int expert_id, uint64_t host_pinned_base,
             size_t host_bytes) {
            CheckStatus(self.ExpertSetHostMirror(
                expert_id, ToPtr(host_pinned_base), host_bytes));
          },
          py::arg("expert_id"), py::arg("host_pinned_base"),
          py::arg("host_bytes"))
      .def(
          "expert_set_layer_used_bytes",
          [](TriPoolVMM& self, int expert_id, int layer_idx, size_t used_bytes) {
            CheckStatus(
                self.ExpertSetLayerUsedBytes(expert_id, layer_idx, used_bytes));
          },
          py::arg("expert_id"), py::arg("layer_idx"), py::arg("used_bytes"))
      .def(
          "expert_load_sync",
          [](TriPoolVMM& self, int expert_id, int start_layer, int end_layer) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.ExpertLoadSync(expert_id, start_layer, end_layer);
            }
            CheckStatus(st);
          },
          py::arg("expert_id"), py::arg("start_layer"), py::arg("end_layer"))
      .def(
          "expert_prefetch_async",
          [](TriPoolVMM& self, int expert_id, int start_layer, int end_layer) {
            CheckStatus(
                self.ExpertPrefetchAsync(expert_id, start_layer, end_layer));
          },
          py::arg("expert_id"), py::arg("start_layer"), py::arg("end_layer"))
      .def(
          "expert_wait_layer",
          [](TriPoolVMM& self, int expert_id, int layer_idx, uint64_t stream) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.ExpertWaitLayer(expert_id, layer_idx, ToPtr(stream));
            }
            CheckStatus(st);
          },
          py::arg("expert_id"), py::arg("layer_idx"), py::arg("stream") = 0ULL)
      .def(
          "expert_sync_h2d",
          [](TriPoolVMM& self, int expert_id) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.ExpertSyncH2d(expert_id);
            }
            CheckStatus(st);
          },
          py::arg("expert_id"))
      .def(
          "expert_evict_range",
          [](TriPoolVMM& self, int expert_id, int start_layer, int end_layer,
             uint64_t stream) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.ExpertEvictRange(expert_id, start_layer, end_layer,
                                         ToPtr(stream));
            }
            CheckStatus(st);
          },
          py::arg("expert_id"), py::arg("start_layer"), py::arg("end_layer"),
          py::arg("stream") = 0ULL)
      .def("expert_is_resident", &TriPoolVMM::ExpertIsResident,
           py::arg("expert_id"), py::arg("layer_idx"))
      .def("expert_resident_count", &TriPoolVMM::ExpertResidentCount,
           py::arg("expert_id"))
      .def(
          "ensure_expert_headroom",
          [](TriPoolVMM& self, int expert_id, size_t needed_bytes,
             const std::vector<uint64_t>& exclude_sessions, uint64_t stream) {
            py::gil_scoped_release rel;
            return self.EnsureExpertHeadroom(
                expert_id, needed_bytes,
                exclude_sessions.empty() ? nullptr : exclude_sessions.data(),
                exclude_sessions.size(), ToPtr(stream));
          },
          py::arg("expert_id"), py::arg("needed_bytes"),
          py::arg("exclude_sessions") = std::vector<uint64_t>{},
          py::arg("stream") = 0ULL);

  // --- NumaMirror & H2dLock ---

  py::class_<MirrorInfo>(m, "MirrorInfo")
      .def_readonly("ptr", &MirrorInfo::ptr)
      .def_readonly("nbytes", &MirrorInfo::nbytes)
      .def_readonly("fd", &MirrorInfo::fd)
      .def_readonly("numa_node", &MirrorInfo::numa_node)
      .def_readonly("inode", &MirrorInfo::inode)
      .def_readonly("numa_bound", &MirrorInfo::numa_bound)
      .def_readonly("is_pinned", &MirrorInfo::is_pinned);

  py::class_<NumaMirror>(m, "NumaMirror", py::buffer_protocol())
      .def_buffer([](NumaMirror& self) -> py::buffer_info {
        if (!self.Data()) throw std::runtime_error("NumaMirror is closed");
        return py::buffer_info(self.Data(), sizeof(uint8_t),
                               py::format_descriptor<uint8_t>::format(), 1,
                               {self.Size()}, {sizeof(uint8_t)});
      })
      .def_static(
          "create",
          [](size_t nbytes, int numa_node, const std::string& name,
             const py::bytes& populate_data) {
            std::string_view sv(populate_data);
            std::unique_ptr<NumaMirror> out;
            CheckStatus(NumaMirror::Create(
                nbytes, numa_node, name,
                sv.empty() ? nullptr : sv.data(), sv.size(), &out));
            return out;
          },
          py::arg("nbytes"), py::arg("numa_node") = 0,
          py::arg("name") = "cf_mirror", py::arg("populate_data") = py::bytes())
      .def_static(
          "attach_proc_fd",
          [](int leader_pid, int leader_fd, size_t nbytes, int numa_node) {
            std::unique_ptr<NumaMirror> out;
            CheckStatus(NumaMirror::AttachProcFd(leader_pid, leader_fd, nbytes,
                                                 numa_node, &out));
            return out;
          },
          py::arg("leader_pid"), py::arg("leader_fd"), py::arg("nbytes"),
          py::arg("numa_node") = 0)
      .def("info", &NumaMirror::Info)
      .def(
          "write",
          [](NumaMirror& self, size_t offset, const py::bytes& data) {
            std::string_view sv(data);
            CheckStatus(self.Write(offset, sv.data(), sv.size()));
          },
          py::arg("offset"), py::arg("data"))
      .def(
          "read",
          [](const NumaMirror& self, size_t offset, size_t length) {
            std::string buf(length, '\0');
            CheckStatus(self.Read(offset, buf.data(), length));
            return py::bytes(buf);
          },
          py::arg("offset"), py::arg("length"))
      .def(
          "pin_cuda",
          [](NumaMirror& self, bool simulated) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.PinCuda(simulated);
            }
            CheckStatus(st);
          },
          py::arg("simulated") = false)
      .def("close", &NumaMirror::Close);

  py::class_<H2dLock>(m, "H2dLock")
      .def(py::init<std::unordered_map<int, int>, int, std::string>(),
           py::arg("gpu_to_group"), py::arg("max_concurrent_per_half") = 1,
           py::arg("lock_dir") = "/tmp/crossfade_h2d_locks")
      .def(
          "acquire_thread",
          [](H2dLock& self, int gpu_id) {
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.AcquireThread(gpu_id);
            }
            CheckStatus(st);
          },
          py::arg("gpu_id"))
      .def("release_thread", &H2dLock::ReleaseThread, py::arg("gpu_id"))
      .def(
          "acquire_flock",
          [](H2dLock& self, int gpu_id) {
            int fd = -1;
            int gid = -1;
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.AcquireFlock(gpu_id, &fd, &gid);
            }
            CheckStatus(st);
            return std::make_pair(fd, gid);
          },
          py::arg("gpu_id"))
      .def_static("release_flock", &H2dLock::ReleaseFlock, py::arg("fd"));

  // --- PeerTransport & InMemoryPeerBus ---

  py::class_<InMemoryPeerBus, std::shared_ptr<InMemoryPeerBus>>(m, "InMemoryPeerBus")
      .def(py::init<int>(), py::arg("world_size"))
      .def_property_readonly("world_size", &InMemoryPeerBus::WorldSize)
      .def("create_endpoint", [](InMemoryPeerBus& self, int rank) {
        std::unique_ptr<PeerTransport> out;
        CheckStatus(self.CreateEndpoint(rank, &out));
        return out;
      });

  py::class_<PeerTransport>(m, "PeerTransport")
      .def_static(
          "create_nccl",
          [](int rank, int world_size, const py::bytes& uid_128,
             int device_index, const std::string& hint_lib_path) {
            std::string_view sv(uid_128);
            if (sv.size() != NcclPeerAdapter::kUniqueIdBytes) {
              throw py::value_error("uid_128 must be exactly 128 bytes");
            }
            std::unique_ptr<PeerTransport> out;
            Status st;
            {
              py::gil_scoped_release rel;
              st = NcclPeerAdapter::Create(
                  rank, world_size, reinterpret_cast<const uint8_t*>(sv.data()),
                  device_index,
                  hint_lib_path.empty() ? nullptr : hint_lib_path.c_str(), &out);
            }
            CheckStatus(st);
            return out;
          },
          py::arg("rank"), py::arg("world_size"), py::arg("uid_128"),
          py::arg("device_index"), py::arg("hint_lib_path") = "")
      .def_static(
          "create_tcp",
          [](int rank, int world_size, const std::string& bind_host) {
            std::unique_ptr<PeerTransport> out;
            CheckStatus(
                TcpPeerAdapter::Create(rank, world_size, bind_host, &out));
            return out;
          },
          py::arg("rank"), py::arg("world_size"),
          py::arg("bind_host") = "127.0.0.1")
      .def_property_readonly("rank", &PeerTransport::Rank)
      .def_property_readonly("world_size", &PeerTransport::WorldSize)
      .def_property_readonly("bound_port", &PeerTransport::BoundPort)
      .def(
          "set_peer_endpoint",
          [](PeerTransport& self, int peer_rank, const std::string& host,
             int port) {
            CheckStatus(self.SetPeerEndpoint(peer_rank, host, port));
          },
          py::arg("peer_rank"), py::arg("host"), py::arg("port"))
      .def(
          "send_bytes",
          [](PeerTransport& self, uint64_t src_ptr, size_t nbytes, int dst_rank,
             uint64_t cuda_stream, bool sync_stream) {
            double ms = 0.0;
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.SendBytes(ToPtr(src_ptr), nbytes, dst_rank,
                                  ToPtr(cuda_stream), sync_stream, &ms);
            }
            CheckStatus(st);
            return ms;
          },
          py::arg("src_ptr"), py::arg("nbytes"), py::arg("dst_rank"),
          py::arg("cuda_stream") = 0ULL, py::arg("sync_stream") = true)
      .def(
          "recv_bytes",
          [](PeerTransport& self, uint64_t dst_ptr, size_t nbytes, int src_rank,
             uint64_t cuda_stream, bool sync_stream) {
            size_t actual = 0;
            double ms = 0.0;
            Status st;
            {
              py::gil_scoped_release rel;
              st = self.RecvBytes(ToPtr(dst_ptr), nbytes, src_rank,
                                  ToPtr(cuda_stream), sync_stream, &actual, &ms);
            }
            CheckStatus(st);
            return std::make_pair(actual, ms);
          },
          py::arg("dst_ptr"), py::arg("nbytes"), py::arg("src_rank"),
          py::arg("cuda_stream") = 0ULL, py::arg("sync_stream") = true)
      .def("close", &PeerTransport::Close,
           py::call_guard<py::gil_scoped_release>());

  // --- Module-level helpers ---

  m.def(
      "nccl_generate_uid",
      [](const std::string& hint_lib_path) {
        uint8_t uid[NcclPeerAdapter::kUniqueIdBytes] = {};
        CheckStatus(NcclPeerAdapter::GenerateUniqueId(
            hint_lib_path.empty() ? nullptr : hint_lib_path.c_str(), uid));
        return py::bytes(reinterpret_cast<const char*>(uid),
                         NcclPeerAdapter::kUniqueIdBytes);
      },
      py::arg("hint_lib_path") = "");

  m.def(
      "cuda_memcpy_dtoh",
      [](int device, uint64_t dst_host_ptr, uint64_t src_va, size_t nbytes) {
        Status st;
        {
          py::gil_scoped_release rel;
          CudaDriver* drv = CudaDriver::Get(&st);
          if (drv) {
            st = drv->MemcpyDtoH(device, ToPtr(dst_host_ptr), src_va, nbytes);
          }
        }
        CheckStatus(st);
      },
      py::arg("device"), py::arg("dst_host_ptr"), py::arg("src_va"),
      py::arg("nbytes"));
}
