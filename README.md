# MorphServe

**MorphServe** is a 100% exact (zero-accuracy-loss), paradigm-aware serving system for native unified multimodal (Interleaved AR + DiT) models such as `BAGEL-7B-MoT` (`tight_mot`) and `InternVL-U` (`bridge_mllm_dit`) on multi-GPU servers (`8×A100-40GB PCIe`, `2×8` multi-node clusters, and `8×A800-80GB NVLink` via runtime hardware calibration).

## Two-Plane Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete 4-layer DAG, verified invariants, and core domain glossary.

1. **C++17 Control & Runtime Engine (`include/morphserve/` + `src/morphserve/` + `cmd/`)**:
   - **`vmm/` (`TriPoolVMM` + `PageBackend`)**: Instance-owned dual-tier (`64 MiB` super-handles ↔ `2 MiB` pages) virtual memory pool unifying Persistent Multimodal KV, Scoped `MemPool` + `CUDAPluggableAllocator` Transient Scratchpads, and Opportunistic Secondary Expert slices across `CudaPageAdapter` (`dlopen("libcuda.so.1")` `cuMemMap`) and `HostMmapPageAdapter` (`mmap` CPU tests).
   - **`runtime/` (`CudaDriver`, `NumaMemfdMirror`, `HalfNodeH2DPacer`, `PeerByteTransport`)**: RAII Linux `memfd_create` + `/proc/<pid>/fd/<fd>` NUMA-bound shared weight mirrors, cross-process `flock` + analytical PCIe half-node H2D pacing, and unified P2P byte transport (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`).
   - **`control/` (`ClusterTopologyProfile`, `OperatorLatencyProfile`, `PolicyConfig`, `WorkerBudgetPlanner`, `PreemptEdfController`, `GpuWaitQueueScheduler`, `PerformanceAtlas`, `DualPathMorphRouter`, `MorphControlEngine`, `ReportAggregator`)**: Authoritative C++17 control plane, 3D roofline performance atlas, EDF slack-coalesced preemption, dual-regime memory planner, and canonical SLO/goodput report aggregation exposed via a pure-C ABI (`include/morphserve/c_api.h` → `libmorphserve_core.so`).
2. **Python Data & Model Engine (`python/morphserve/`)**:
   - **`models/` (`CPTGModelAdapter` + `GpuCPTGAdapterMixin`)**: `BagelCPTGAdapter` (`tight_mot`), `InternVLUCPTGAdapter` (`bridge_mllm_dit`), and `SyntheticCPTGAdapter`.
   - **`kernels/`**: Longest Exact Causal Prefix (`LECP`) CoW KV sharing, Triton `FlashPrefix-CFG` / `Cascade-CFG` two-pass attention + online-softmax LSE merge, bit-exact `float64` zero-CPU `GpuInPlaceLoopback` bicubic resize, and decode-only batch-invariant Triton GEMM/RMSNorm/SDPA (`batch_invariant_gemm`).
   - **`vmm/`, `worker/`, `router/`, `runtime/`, `engine/`, `bench/`, `tools/`**: Python tensor/lifecycle subsystems atop `morphserve._core` (`libmorphserve_core.so`), `Interleaved-Bench v2`, `ExactnessEvaluator`, runtime hardware calibration (`tools/calibrate_hw_profile.py`), and OSDI '27 evaluation runners.

## Repository Layout

```text
morphserve/
├── include/morphserve/        # Public C++17 headers (.hpp) & pure C ABI (c_api.h)
│   ├── control/               # Topology, policy, budget_planner, preempt_edf, gpu_wait_queue, atlas, router, report_aggregator, controller
│   ├── runtime/               # cuda_driver, numa_mirror, h2d_pacer, peer_transport
│   └── vmm/                   # page_backend, tripool_vmm
├── src/morphserve/            # C++17 implementations (.cpp) -> libmorphserve_core.so
├── cmd/                       # Standalone C++17 CUDA VMM probe CLI (tripool_vmm_probe.cpp)
├── python/morphserve/         # Python data & model engine (torch / Triton / vllm-omni)
├── tests/
│   ├── cpp/                   # Native C++17 CTest suites (4 binaries)
│   └── python/                # Offline & CUDA-driver pytest suites (17 modules)
├── deploy/kairos/             # build_stage.sh, active Kairos runners, v2 job templates & vendored nlohmann/json
├── docs/ARCHITECTURE.md       # 4-layer architecture, verified invariants & domain glossary
├── results/                   # Curated hardware profiles & OSDI '27 JSON artifacts (see results/README.md)
├── migration_A800.md          # 8×A800-80GB NVLink operational runbook
├── CMakeLists.txt             # Zero-nvcc / zero-pybind11 C++17 build definition
└── pyproject.toml             # Package & pytest configuration
```

## Cluster Build & Verification (`jjjkairos`)

All remote operations follow workspace `AGENTS.md` and `../kairos-toolkit/README.md`:
- **No image builds** (local WSL or cluster). Reuse `192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2`.
- **Write-once staged source publish**: Stages the Git commit to `.src-<sha>/`; the first container job invokes `deploy/kairos/scripts/build_stage.sh` in container `/tmp` to compile `libmorphserve_core.so` and `tripool_vmm_probe` and atomically publish `builds/<sha>/`:
  ```bash
  bash ../kairos-toolkit/tools/deploy_build.sh \
    --project MORPHSERVE \
    --repo /mnt/e/000_code/zyd-2026/morphserve \
    --mode stage \
    --runtime-image 192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2 \
    --build-cmd 'bash "$SRC_DIR/deploy/kairos/scripts/build_stage.sh"'
  ```
- **Stage-1 verification & job submission**: Compile and run all 4 CTest binaries + the pytest suite via the 1×1 GPU Stage-1 gate (`deploy/kairos/scripts/16_osdi27_stage1_1gpu_gate.sh`), and submit queued multi-GPU jobs via `../kairos-toolkit/tools/kairos_queue.py`.
- **Shared storage discipline**: Ephemeral caches (`HF_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`) are forced to container-local `/tmp`; `/data` stop line is strictly enforced (`<= 790G / < 80%` deploy gate, `<= 805G / < 81%` runtime gate, `810G / 82%` hard stop).
- **8×A800-80GB NVLink runs**: See [migration_A800.md](migration_A800.md) for `uv` CUDA 12.9 setup and runtime topology/SLO calibration (`MORPHSERVE_TOPOLOGY_JSON`, `MORPHSERVE_OP_PROFILE_JSON`).
