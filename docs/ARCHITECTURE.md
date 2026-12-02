# MorphServe Architecture

MorphServe is an exact (zero-accuracy-loss), paradigm-aware serving system for unified multimodal models (`BAGEL-7B-MoT` `tight_mot` and `InternVL-U` `bridge_mllm_dit`) on commodity multi-GPU PCIe servers (`8×A100-PCIE-40GB` and `2×8` multi-node clusters).

## 1. Strict Top-Down 4-Layer DAG & Two-Plane Deep-Module Architecture

MorphServe enforces a **strict unidirectional top-down dependency DAG** across four runtime layers (zero `models -> engine` reverse imports, zero `vmm -> concrete model` attribute graphs, and model-agnostic worker/transfer planes), separated into a zero-`nvcc`/zero-`pybind11` **C++17 Core (`libmorphserve_core.so`)** and a cohesive **Python Data & Model Engine (`python/morphserve/`)**:

```text
Layer 1 — Cluster Orchestration & Control
  engine/cluster_engine.py   (session lifecycle, telemetry sync, suite orchestration)
  ├── engine/gpu_scheduler.py (MemorySlackGpuLock, ClusterWorkStealPool)
  ├── engine/state_transfer.py (ClusterStateShipper: streaming/packed NCCL + SHM)
  ├── engine/config.py       (EnginePolicyConfig, RunWindowOptions, WorkerBudgetPlanner facade)
  └── C++ control/           (MorphControlEngine, ReportAggregator, DualPathMorphRouter,
                              WorkerBudgetPlanner, PerformanceAtlas, PreemptEdfController,
                              GpuWaitQueueScheduler, ClusterTopologyProfile, PolicyConfig)

Layer 2 — Worker Fleet & Transport (100% Model-Agnostic)
  engine/worker_runtime.py + worker_proc.py + multinode_fleet.py
  └── C++ runtime/           (PeerByteTransport, NumaMemfdMirror, HalfNodeH2DPacer, CudaDriver)

Layer 3 — Model Adapters, Per-GPU Preemption & Lossless Kernels
  models/base.py             (CPTGModelAdapter, GpuCPTGAdapterMixin, NeedsMainThreadRecomputeError,
                              generic tensor-view chunk copy, is_context_pinned, supports_stream_transfer)
  ├── models/bagel_loader.py + bagel_context.py + bagel_adapter.py
  ├── models/internvl_u_loader.py + internvl_u_adapter.py
  ├── worker/                (BagelExecutionInterceptor, UnifiedPreemptiveScheduler)
  └── kernels/               (lecp_cache, cfg_prefix_attn, gpu_loopback, batch_invariant_gemm)

Layer 4 — Per-GPU Virtual Memory Substrate (100% Model-Agnostic)
  vmm/ (tripool.py, kv_cache.py, pager.py) -> C++ vmm/ (TriPoolVMM, PageBackend)
```

### Plane A — C++17 Core (`include/morphserve/` + `src/morphserve/`, `13,303` LOC)

| Subsystem | Files | LOC | Core Responsibility & Key Deep Modules |
| --- | ---: | ---: | --- |
| `vmm/` | 2 `.cpp` + 2 `.hpp` | 3,691 | **`TriPoolVMM` & `PageBackend`**: Dual-tier (`64 MiB` super-handle ↔ `2 MiB` fine-page) CUDA VMM pool (`dlopen("libcuda.so.1")` `cuMemMap`) unifying Persistent KV (`Arena-1`), Scoped-VAE `CUDAPluggableAllocator` Transient Scratchpads (`Arena-2`), and Opportunistic Secondary Expert slices (`Arena-3`) with batch drop-clean eviction, session-slab single-barrier swap-in, direct host-slab migration views, variable-stride topological co-paging, `try_coalesce_fine_to_super_locked`, `kv_regions_free_batch`, and `HostMmapPageAdapter` CPU backend. |
| `runtime/` | 4 `.cpp` + 4 `.hpp` | 1,831 | **`CudaDriver`, `NumaMemfdMirror`, `HalfNodeH2DPacer`, `PeerByteTransport`**: RAII Linux `memfd_create` + `/proc/<pid>/fd/<fd>` shared per-NUMA-socket read-only expert mirrors (`4×` host RAM reduction on 8-GPU nodes), cross-process `flock` + PCIe half-node H2D pacing, and unified P2P transport (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`). |
| `control/` | 10 `.cpp` + 10 `.hpp` | 6,049 | **`MorphControlEngine` (`287` LOC online planner)**, **`ReportAggregator` (`1,189` LOC offline SLO/CDF/report aggregation)**, **`WorkerBudgetPlanner` (unified BAGEL + InternVL-U memory/quota planning)**, **`DualPathMorphRouter` (3D roofline `PerformanceAtlas`, soft-role affinity clustering, explicit `reserve_dit_queue`/`reassign_dit_reservation`)**, **`GpuWaitQueueScheduler` (causal session-utility scheduler)**, and **`PreemptEdfController` (batch-width-aware $k$-layer EDF preemption)**. |
| `c_api` | 1 `.cpp` + 1 `.h` | 1,732 | **Orthogonal Pure-C ABI (`109` exported symbols)**: Thin binary fast paths for VMM/mirror/transport hot loops plus 4 orthogonal JSON RPC dispatchers (`ms_control_rpc_json`, `ms_router_op_json`, `ms_ctrl_op_json`, `ms_gpu_queue_op_json`). |

### Plane B — Python Data & Model Engine (`python/morphserve/`, `28,560` LOC)

| Subsystem | Files | LOC | Core Responsibility & Key Deep Modules |
| --- | ---: | ---: | --- |
| `models/` | 7 | 6,656 | **`base.py` (`CPTGModelAdapter`, `GpuCPTGAdapterMixin`, shared contracts & chunk copy)**, **`bagel_loader.py` + `bagel_context.py` + `bagel_adapter.py`** (vllm-omni loading & partition builder, session/speculative-loopback/wire context, BAGEL inference), and **`internvl_u_loader.py` + `internvl_u_adapter.py`** (InternVL-U decoder/VLM partition builders & Regime A/B preemption). |
| `engine/` | 9 | 5,793 | **`cluster_engine.py`** (session lifecycle & telemetry sync), **`gpu_scheduler.py`** (`MemorySlackGpuLock`, `ClusterWorkStealPool` late-binding work-stealing), **`state_transfer.py`** (`ClusterStateShipper` streaming/packed NCCL + SHM with AB-BA deadlock-free locking), **`worker_runtime.py` + `worker_proc.py` + `multinode_fleet.py`** (100% model-agnostic 6-queue worker & multi-node fleet), **`config.py`** (thin C++ RPC facade), and **`workload.py`**. |
| `vmm/` | 4 | 3,017 | **`tripool.py`**, **`kv_cache.py` (`VmmNaiveCache`)**, **`pager.py` (`LayerExpertPager`, model-agnostic)**: 2 MiB paged VA-stable KV cache with atomic K/V OOM rollback, fast-AR pre-reserve, direct host-swapped stream views, and asynchronous layer-pipelined expert paging. |
| `worker/` | 3 | 1,564 | **`bagel_interceptor.py`**, **`preemptive_scheduler.py`**: $k$-layer EDF preemption, mid-DiT strict-quota VMM admission gate + deferral, `[B, D]` iteration-level multimodal AR microbatching, and decode-only batch-invariant GEMM hooks. |
| `kernels/` | 5 | 1,587 | **`lecp_cache.py`**, **`cfg_prefix_attn.py`**, **`gpu_loopback.py`**, **`batch_invariant_gemm.py`**: Zero-copy LECP CoW CFG prefix sharing, FlashPrefix/Cascade-CFG online-softmax attention, bit-exact `float64` GPU in-place loopback (`SSIM = 1.0000`), and decode-only batch-invariant Triton GEMM (`B=1..8` bit-exactness). |
| `router/` & `runtime/` | 5 | 1,519 | **`cost_router.py`**, **`topology.py`**, **`peer_transport.py`**: Python facades over C++17 router/topology/NCCL primitives. |
| `bench/` & `tools/` & root | 19 | 8,424 | **`harness.py`**, **`exactness.py`**, **`interleaved_bench.py`**, OSDI '27 runners (`run_phase2_bagel_main.py`, `run_vllm_omni_baseline_8gpu.py`, `validate_phase2_internvl_u.py`, `validate_phase2_multinode_2x8.py`, `validate_module{1..4}_*.py`, `probe_innov1_batch_invariant.py`), `_core.py`, `telemetry.py`, and HF staging tools. |

## 2. Verified Architectural Invariants

1. **Module 1 (TriPool-VMM)**: `2 MiB` fine / `64 MiB` super dual-tier pool (`12,544 MiB` BAGEL Gen Expert; `35.0 GiB` constrained quota `fine=1,920, vmm=14,464, reserve=1,408(8G)/1,216(1G), pt_cap=19,968(8G)/20,160(1G)`), batch drop-clean eviction, session-slab swap-in, Scoped-VAE `MemPool` (`memory_fraction = 1.0` across `cloner`, exact `pool_live_b` subtraction, `cloner_ok` HWM guard), variable-stride topological co-paging, and `reset_for_new_suite()`.
2. **Module 2 (Dual-Path Routing & NUMA Transport)**: Topology-aware `state_ship` vs `in_place_morph` (`+512 MiB` headroom guard, additive PCIe BW drift), soft-role affinity clustering, NUMA `memfd` shared mirrors, half-node paced H2D, direct swapped-KV migration, late-binding work-stealing, and non-blocking `UNPIN_STREAM_CTX` `kv_regions_free_batch`.
3. **Module 3 (Cross-Paradigm State De-Redundancy)**: Zero-copy LECP CoW CFG KV prefix sharing, bit-exact `float64` GPU loopback (`B=1` `SSIM = 1.0000`), and think-time causal read-only speculative VAE/ViT loopback prewarm.
4. **Module 4 (Preemptive Scheduling)**: Batch-width-aware adaptive $k$-layer EDF preemption, mid-DiT strict-quota VMM admission gate + deferral, `[B, D]` iteration-level multimodal AR microbatching with decode-only batch-invariant Triton GEMMs, and causal session-utility `GpuWaitQueueScheduler`.

## 3. Native CTest & Python Test Suites

- **C++17 CTest (`tests/cpp/`, 4 binaries)**: `test_tripool_vmm`, `test_runtime_transport`, `test_control_engine`, `test_c_api` (compiled via `CMakeLists.txt` and `deploy/kairos/scripts/build_stage.sh` in Kairos container `/tmp`).
- **Python pytest (`tests/python/`, 13 test modules)**: `test_deploy_contracts`, `test_vmm_and_pager`, `test_kernels_cfg_loopback`, `test_models_adapters`, `test_worker_preemption`, `test_engine_cluster`, `test_flashgen_resonator_upgrades`, `test_sim_and_bench`, `test_commit1_opt_controls`, `test_innov1_batch_invariant`, `test_innov3_speculative_loopback`, `test_innov4_work_stealing_utility`, `test_innov5_copaging_affinity`.
