# Crossfade

**Crossfade** is an elastic serving engine for unified multimodal models (e.g., BAGEL-7B-MoT, InternVL-U) running interleaved autoregressive (AR) understanding and diffusion (DiT) generation sessions under joint AR/DiT SLOs.

## Three-Plane Decoupled Architecture

```text
Crossfade/
├── cpp/control/            # Plane 1: libcrossfade_control.so (C++17, zero CUDA/JSON/OS deps)
│   ├── topology_atlas.{h,cc}    # Interconnect tiers, PCIe/NVLink/inter-node BW, 3D Morph Atlas
│   ├── cluster_router.{h,cc}    # Dual-path router, work-steal selector, H2D timeline, causal gamma
│   ├── gpu_wait_queue.{h,cc}    # Memory-slack / EDF / aging / bypass-cap per-GPU queue
│   ├── edf_scheduler.{h,cc}     # Sub-step layer-chunked EDF preemption scheduler (Alg. 1)
│   └── control_c_api.{h,cc}     # Pure binary C ABI (cf_router_*, cf_queue_*, cf_edf_*)
├── cpp/runtime/            # Plane 2: libcrossfade_runtime.so (C++17, zero policy/JSON deps)
│   ├── status.h                 # Value-type Status + CF_ERR_OOM propagation
│   ├── cuda_driver.{h,cc}       # Dynamic libcuda.so loader & portable host pinning
│   ├── page_backend.{h,cc}      # Virtual PageBackend seam (CudaPageAdapter / HostMmapPageAdapter)
│   ├── tripool_vmm.{h,cc}       # TriPool-VMM (Arena 1 KV, Arena 2 Transient, Arena 3 Experts)
│   ├── numa_mirror.{h,cc}       # NUMA-pinned memfd shared expert mirror & half-node H2dLock
│   ├── peer_transport.{h,cc}    # PeerTransport (NCCL / TCP / InMemoryByteBus)
│   └── runtime_c_api.{h,cc}     # Pure binary C ABI (cf_vmm_*, cf_mirror_*, cf_transport_*, cf_alloc)
├── python/crossfade/       # Plane 3: Python Data & Orchestration Plane
│   ├── _ffi.py                  # Pure ctypes binary bindings to both .so libraries
│   ├── config.py                # 3 frozen dataclasses: VmmConfig, PreemptConfig, ClusterConfig
│   ├── protocol.py              # Frozen 3-channel worker commands & SessionResult
│   ├── orchestrator.py          # Async CrossfadeOrchestrator, ControlRouter, GpuLock, StateShipper
│   ├── fleet.py                 # WorkerFleet seam: InMemoryFleet, LocalMpFleet, MultiNodeTcpFleet
│   ├── telemetry.py             # Shared percentile, is_oom_exception, GpuNvmlPoller
│   ├── runtime/                 # vmm.py, memory.py (HbmBudgetManager), preempt.py, worker.py
│   ├── models/                  # base.py, vllm_quarantine.py, bagel.py, internvl_u.py, synthetic.py
│   └── kernels/                 # E1 lecp_cache.py, E2 gpu_loopback.py, E3 batch_invariant.py
├── eval/                   # External evaluation harness (baselines, workloads, metrics, exactness, runners)
├── tools/                  # calibrate_hw_profile.py, fetch_hf.py, verify_model.py
├── deploy/                 # build.sh, test_gate.sh, run_eval.sh
├── tests/                  # C++ GoogleTest-compatible (2 suites) + Python interface tests (10 suites)
└── results/                # Immutable OSDI '27 experimental ledger (read-only)
```

## Build & Verification

```bash
# 1. Offline zero-dependency C++17 build (or use CMake)
bash deploy/build.sh

# 2. Full C++ + Python verification gate
bash deploy/test_gate.sh

# 3. CMake + CTest build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Running Evaluations

```bash
# BAGEL-7B-MoT QPS sweep / static splits / ablations
bash deploy/run_eval.sh bagel --out-dir out_bagel --mode qps_sweep --qps-list 0.20,0.40,0.80

# InternVL-U dual-regime (40 GB + 12 GiB constrained)
bash deploy/run_eval.sh internvl_u --out-dir out_ivlu --constrained-gib 12.0

# 2x8 Multi-Node cross-node routing verification or distributed serving
bash deploy/run_eval.sh multinode --role routing_check
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [GLOSSARY.md](GLOSSARY.md) for system invariants and terminology.
