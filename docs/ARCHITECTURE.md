# MorphServe Architecture

MorphServe is an exact (zero-accuracy-loss), paradigm-aware serving system for unified multimodal models (`BAGEL-7B-MoT` `tight_mot` and `InternVL-U` `bridge_mllm_dit`) on commodity multi-GPU PCIe servers (`8×A100-PCIE-40GB` and `2×8` multi-node clusters).

## 1. Two-Plane Deep-Module Architecture

MorphServe separates stateful scheduling, virtual memory management, and transport into a zero-`nvcc`/zero-`pybind11` **C++17 Core (`libmorphserve_core.so`)**, while keeping PyTorch/Triton tensor execution and model adapters inside a cohesive **Python Data & Model Engine (`python/morphserve/`)**.

### Plane A — C++17 Core (`include/morphserve/` + `src/morphserve/`, `12,395` LOC)

| Subsystem | Files | LOC | Core Responsibility & Key Deep Modules |
| --- | ---: | ---: | --- |
| `vmm/` | 2 `.cpp` + 2 `.hpp` | 3,392 | **`TriPoolVMM` & `PageBackend`**: Dual-tier (`64 MiB` super-handle ↔ `2 MiB` fine-page) CUDA VMM pool (`dlopen("libcuda.so.1")` `cuMemMap`) unifying Persistent KV (`Arena-1`), Scoped-VAE `CUDAPluggableAllocator` Transient Scratchpads (`Arena-2`), and Opportunistic Secondary Expert slices (`Arena-3`) with drop-clean eviction, bidirectional 32×2 MiB super-bundling, `try_coalesce_fine_to_super_locked`, `kv_regions_free_batch`, `reset_suite_stats`, and `HostMmapPageAdapter` CPU test backend. |
| `runtime/` | 4 `.cpp` + 4 `.hpp` | 1,758 | **`CudaDriver`, `NumaMemfdMirror`, `HalfNodeH2DPacer`, `PeerByteTransport`**: RAII Linux `memfd_create` + `/proc/<pid>/fd/<fd>` shared per-NUMA-socket read-only expert mirrors (`4×` host RAM reduction on 8-GPU nodes), cross-process `flock` + PCIe half-node H2D pacing, and unified P2P transport (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`). |
| `control/` | 9 `.cpp` + 9 `.hpp` | 5,636 | **`ClusterTopologyProfile`, `PolicyConfig`, `WorkerBudgetPlanner`, `PreemptEdfController`, `GpuWaitQueueScheduler`, `PerformanceAtlas`, `DualPathMorphRouter`, `MorphControlEngine`**: Authoritative control plane, 3D roofline `PerformanceAtlas`, topology-aware dual-path router (`state_ship` vs `in_place_morph` with `+512 MiB` guard), causal `GpuWaitQueueScheduler`, $k$-layer EDF preemption math, and canonical SLO/goodput report aggregation. |
| `c_api` | 1 `.cpp` + 1 `.h` | 1,609 | **Orthogonal Pure-C ABI (`109` symbols)**: Thin binary fast paths for VMM/mirror/transport hot loops plus 4 orthogonal JSON RPC dispatchers (`ms_control_rpc_json`, `ms_router_op_json`, `ms_ctrl_op_json`, `ms_gpu_queue_op_json`) eliminating per-field C shims. |

### Plane B — Python Data & Model Engine (`python/morphserve/`, `25,144` LOC)

| Subsystem | Files | LOC | Core Responsibility & Key Deep Modules |
| --- | ---: | ---: | --- |
| `models/` | 5 | 5,732 | **`CPTGModelAdapter` + `GpuCPTGAdapterMixin` (`base.py`)**, **`BagelCPTGAdapter` (`bagel_adapter.py`)**, **`InternVLUCPTGAdapter` (`internvl_u_adapter.py`)**, **`SyntheticCPTGAdapter` (`synthetic_adapter.py`)**: Shared GPU runtime machinery (quota binding, OOM reclaim/retry, Scoped-VAE `MemPool` headroom & `cloner_ok` HWM guard, KV eviction/swap/recompute, non-blocking `UNPIN_STREAM_CTX` batch free, preemption deferral hooks, `reset_for_new_suite()` barrier + coalesce) lifted into `GpuCPTGAdapterMixin`, leaving model adapters focused on architecture-specific forward/weight/cache logic. |
| `engine/` | 7 | 4,493 | **`MorphServeClusterEngine` (`cluster_engine.py`)**, **`UnifiedWorkerRuntime` (`worker_runtime.py`)**, **`LocalNodeWorkerHost` / `TcpMultinodeWorkerFleet` (`worker_proc.py`)**, **`EnginePolicyConfig` (`config.py`)**, **`WorkloadSuite` (`workload.py`)**: Per-worker `CUDA_VISIBLE_DEVICES` isolation, K8s-aware `_GpuNvmlPoller` (`exact_pid`), per-rank `nvml_within_quota` enforcement, and single/multi-node orchestration. |
| `vmm/` | 4 | 2,796 | **`TriPoolVMM` (`tripool.py`)**, **`VmmNaiveCache` (`kv_cache.py`)**, **`LayerExpertPager` (`pager.py`)**: 2 MiB paged VA-stable KV cache with atomic K/V OOM rollback, fast-AR pre-reserve, partial-swap zombie reclaim, and asynchronous layer-pipelined expert paging. |
| `worker/` | 3 | 1,445 | **`BagelExecutionInterceptor` (`bagel_hooks.py`)**, **`UnifiedPreemptiveScheduler` (`preemptive_scheduler.py`)**: $k$-layer EDF preemption, mid-DiT strict-quota VMM admission gate & deferral, and `[B, D]` packed AR microbatching. |
| `kernels/` | 4 | 1,161 | **`cfg_prefix_attn.py`**, **`gpu_loopback.py`**, **`lecp_cache.py`**: Zero-copy LECP CoW CFG KV prefix sharing, two-pass FlashPrefix/Cascade-CFG online-softmax attention, and bit-exact `float64` Pillow 22-bit fixed-point bicubic GPU in-place loopback (`SSIM = 1.0000`). |
| `router/` & `runtime/` | 5 | 1,296 | **`DualPathMorphRouter` (`dual_path.py`)**, **`ClusterTopologyProfile` (`topology.py`)**, **`DirectNcclMesh` (`peer_transport.py`)**: Python facades over C++17 router/topology/NCCL primitives. |
| `bench/` & `tools/` & root | 18 | 8,211 | **`BenchmarkRunner` + shared BAGEL validation helpers (`harness.py`)**, **`ExactnessEvaluator` (`exactness.py`)**, **`Interleaved-Bench v2` (`interleaved_bench.py`)**, OSDI '27 runners (`run_phase2_bagel_main.py`, `run_vllm_omni_baseline_8gpu.py`, `validate_phase2_internvl_u.py`, `validate_phase2_multinode_2x8.py`, `validate_module{1..4}_*.py`), `_core.py`, `telemetry.py`, and HF staging tools. |

## 2. Verified Architectural Invariants

1. **Module 1 (TriPool-VMM)**: `2 MiB` fine / `64 MiB` super dual-tier pool (`12,544 MiB` BAGEL Gen Expert; `35.0 GiB` constrained quota `fine=1,920, vmm=14,464, reserve=1,408(8G)/1,216(1G), pt_cap=19,968(8G)/20,160(1G)`), Drop-Clean eviction, Scoped-VAE `MemPool` (`memory_fraction = 1.0` across `cloner`, exact `pool_live_b` subtraction, `cloner_ok` HWM guard), atomic K/V OOM rollback, partial-swap zombie reclaim, and `reset_for_new_suite()` (`sync_expert_h2d` + `flush_kv_swaps` + `coalesce_fine_to_super(0)` + `reset_suite_stats()`).
2. **Module 2 (Dual-Path Routing & NUMA Transport)**: Topology-aware `state_ship` vs `in_place_morph` (`+512 MiB` headroom guard), NUMA `memfd` shared mirrors, half-node paced H2D, and non-blocking `_xfer_send_stream` `UNPIN_STREAM_CTX` `kv_regions_free_batch`.
3. **Module 3 (Cross-Paradigm State De-Redundancy)**: Zero-copy LECP CoW CFG KV prefix sharing and bit-exact `float64` GPU loopback (`B=1` `SSIM = 1.0000`).
4. **Module 4 (Preemptive Scheduling)**: Adaptive $k$-layer EDF preemption, mid-DiT strict-quota VMM admission gate + deferral, `[B, D]` packed AR microbatching, and causal `GpuWaitQueueScheduler`.

## 3. Native CTest & Python Test Suites

- **C++17 CTest (`tests/cpp/`, 4 binaries)**: `test_tripool_vmm`, `test_runtime_transport`, `test_control_engine`, `test_c_api` (all compiled via `CMakeLists.txt` and `deploy/kairos/scripts/build_stage.sh` in Kairos container `/tmp`).
- **Python pytest (`tests/python/`, 8 test modules)**: `test_deploy_contracts`, `test_vmm_and_pager`, `test_kernels_cfg_loopback`, `test_models_adapters`, `test_worker_preemption`, `test_engine_cluster`, `test_flashgen_resonator_upgrades`, `test_sim_and_bench` (workload/harness/exactness/runner tests).
