# MorphServe Architecture

MorphServe is an exact (zero-accuracy-loss), paradigm-aware serving system for unified multimodal models (`BAGEL-7B-MoT` `tight_mot` and `InternVL-U` `bridge_mllm_dit`) on multi-GPU servers (`8×A100-PCIE-40GB`, `2×8` multi-node clusters, and `8×A800-SXM4-80GB NVLink` via runtime hardware calibration).

## 1. Strict Top-Down 4-Layer DAG & Two-Plane Architecture

MorphServe enforces a **strict unidirectional top-down dependency DAG** across four runtime layers (zero `models -> engine` reverse imports, zero `vmm -> concrete model` attribute graphs, and model-agnostic worker/transfer planes), separated into a zero-`nvcc`/zero-`pybind11` **C++17 Core (`libmorphserve_core.so`)** and a **Python Data & Model Engine (`python/morphserve/`)**:

```text
Layer 1 — Cluster Orchestration & Control
  engine/cluster_engine.py   (session lifecycle, telemetry sync, suite orchestration)
  ├── engine/gpu_scheduler.py (MemorySlackGpuLock, ClusterWorkStealPool)
  ├── engine/state_transfer.py (ClusterStateShipper: streaming/packed NCCL + SHM)
  ├── engine/config.py       (EnginePolicyConfig, RunWindowOptions, WorkerBudgetPlanner facade)
  └── C++ control/           (MorphControlEngine, ReportAggregator, DualPathMorphRouter,
                              WorkerBudgetPlanner, PerformanceAtlas, PreemptEdfController,
                              GpuWaitQueueScheduler, ClusterTopologyProfile, OperatorLatencyProfile, PolicyConfig)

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

### Plane A — C++17 Core (`include/morphserve/` + `src/morphserve/`)

| Subsystem | Core Responsibility & Key Deep Modules |
| --- | --- |
| `vmm/` | **`TriPoolVMM` & `PageBackend`**: Dual-tier (`64 MiB` super-handle ↔ `2 MiB` fine-page) CUDA VMM pool (`dlopen("libcuda.so.1")` `cuMemMap`) unifying Persistent KV (`Arena-1`), Scoped-VAE `CUDAPluggableAllocator` Transient Scratchpads (`Arena-2`), and Opportunistic Secondary Expert slices (`Arena-3`) with batch drop-clean eviction, session-slab single-barrier swap-in, direct host-slab migration views, variable-stride topological co-paging, `try_coalesce_fine_to_super_locked`, `kv_regions_free_batch`, and `HostMmapPageAdapter` CPU backend. |
| `runtime/` | **`CudaDriver`, `NumaMemfdMirror`, `HalfNodeH2DPacer`, `PeerByteTransport`**: RAII Linux `memfd_create` + `/proc/<pid>/fd/<fd>` shared per-NUMA-socket read-only expert mirrors (`4×` host RAM reduction on 8-GPU nodes), cross-process `flock` + PCIe half-node H2D pacing, and unified P2P transport (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`). |
| `control/` | **`MorphControlEngine`** (online planner & causal telemetry), **`ReportAggregator`** (canonical offline SLO/CDF/goodput & arrival-CV aggregation), **`ClusterTopologyProfile` & `OperatorLatencyProfile`** (3-tier interconnect & runtime-calibrated hardware/SLO profiles via `MORPHSERVE_TOPOLOGY_JSON` / `MORPHSERVE_OP_PROFILE_JSON`), **`WorkerBudgetPlanner`** (unified BAGEL + InternVL-U memory/quota planning), **`DualPathMorphRouter`** (3D roofline `PerformanceAtlas`, resolution-aware AR placement, soft-role affinity clustering, `reserve_dit_queue`/`reassign_dit_reservation`), **`GpuWaitQueueScheduler`** (3-bucket causal Moore-Hodgson EDF/SRPT `memory_slack` scheduler with deadline-safe memory-fit bypass and anti-starvation aging), and **`PreemptEdfController`** (batch-width-aware $k$-layer EDF preemption). |
| `c_api` | **Orthogonal Pure-C ABI (`include/morphserve/c_api.h` + `src/morphserve/c_api.cpp`)**: Thin binary fast paths for VMM/mirror/transport hot loops plus 4 JSON RPC dispatchers (`ms_control_rpc_json`, `ms_router_op_json`, `ms_ctrl_op_json`, `ms_gpu_queue_op_json`). |

### Plane B — Python Data & Model Engine (`python/morphserve/`)

| Subsystem | Core Responsibility & Key Modules |
| --- | --- |
| `models/` | **`base.py`** (`CPTGModelAdapter`, `GpuCPTGAdapterMixin`, shared contracts & chunk copy), **`bagel_{loader,context,adapter}.py`** (`vllm-omni` loading, expert partition, speculative loopback, wire serialization, BAGEL inference), and **`internvl_u_{loader,adapter}.py`** (InternVL-U decoder/VLM partitions & Regime A/B preemption). |
| `engine/` | **`cluster_engine.py`** (session lifecycle & telemetry sync), **`gpu_scheduler.py`** (`MemorySlackGpuLock`, `ClusterWorkStealPool`), **`state_transfer.py`** (`ClusterStateShipper` streaming/packed NCCL + SHM with AB-BA deadlock-free locking), **`worker_runtime.py` + `worker_proc.py` + `multinode_fleet.py`** (model-agnostic 6-queue worker & multi-node fleet), **`config.py`** (thin C++ RPC facade), and **`workload.py`**. |
| `vmm/` | **`tripool.py`**, **`kv_cache.py` (`VmmNaiveCache`)**, **`pager.py` (`LayerExpertPager`, model-agnostic)**: 2 MiB paged VA-stable KV cache with atomic K/V OOM rollback, fast-AR pre-reserve, direct host-swapped stream views, and asynchronous layer-pipelined expert paging. |
| `worker/` | **`bagel_interceptor.py`**, **`preemptive_scheduler.py`**: $k$-layer EDF preemption, mid-DiT strict-quota VMM admission gate + deferral, `[B, D]` iteration-level multimodal AR microbatching, and decode-only batch-invariant GEMM hooks. |
| `kernels/` | **`lecp_cache.py`**, **`cfg_prefix_attn.py`**, **`gpu_loopback.py`**, **`batch_invariant_gemm.py`**: Zero-copy LECP CoW CFG prefix sharing, FlashPrefix/Cascade-CFG online-softmax attention, bit-exact `float64` GPU in-place loopback (`SSIM = 1.0000`), and decode-only batch-invariant Triton GEMM/RMSNorm/SDPA (`B=1..8` bit-exactness). |
| `router/` & `runtime/` | **`cost_router.py`**, **`topology.py`**, **`peer_transport.py`**: Python facades over C++17 router, topology/hardware-profile loader, and NCCL/TCP/in-memory peer transports. |
| `bench/` & `tools/` | **`harness.py`**, **`exactness.py`**, **`interleaved_bench.py`**, OSDI '27 runners (`run_phase2_bagel_main.py`, `run_vllm_omni_baseline_8gpu.py`, `validate_phase2_internvl_u.py`, `validate_phase2_multinode_2x8.py`, `validate_module{1..4}_*.py`), microbenchmark probes (`probe_innov1_batch_invariant.py`, `probe_innov2_green_ctx_piggyback.py`, `probe_m4_cudagraph_sensitivity.py`), hardware calibration (`tools/calibrate_hw_profile.py`), HF staging (`tools/fetch_hf.py`, `tools/verify_model.py`), `_core.py`, and `telemetry.py`. |

## 2. Verified Architectural Invariants

1. **Module 1 (TriPool-VMM)**: `2 MiB` fine / `64 MiB` super dual-tier pool (`12,544 MiB` BAGEL Gen Expert; equalized `2,816 MiB` non-VAE PyTorch floor for elastic 40 GB KV borrowing; `35.0 GiB` constrained quota `fine=1,920, vmm=14,464, reserve=1,408(8G)/1,216(1G), pt_cap=19,968(8G)/20,160(1G)`), batch drop-clean eviction, session-slab swap-in, headroom-gated Scoped-VAE `MemPool` (`_should_scope_vae` for `b=1/b=2` and constrained quotas; `memory_fraction = 1.0` across `cloner`, exact `pool_live_b` subtraction, `cloner_ok` HWM guard), variable-stride topological co-paging, and `reset_for_new_suite()`.
2. **Module 2 (Dual-Path Routing & NUMA Transport)**: Topology-aware `state_ship` vs `in_place_morph` over calibrated fabric-tier bandwidth $R_{\text{p2p}}(\tau)$, handoff $T_{\text{ho}}(\tau)$, per-root PCIe pacer wait $W_{\text{h2d}}(g)$, and two-stage pipeline stall $T_{\text{dma}}(g)$ (with `+512 MiB` busy-destination headroom guard, `2.0 s` hot-peer hysteresis, and bandwidth-scaled cross-node cap), resolution-aware AR placement, soft-role affinity clustering, NUMA `memfd` shared mirrors, half-node paced H2D, direct swapped-KV migration, late-binding work-stealing, and non-blocking `UNPIN_STREAM_CTX` `kv_regions_free_batch`.
3. **Module 3 (Cross-Paradigm State De-Redundancy)**: Zero-copy LECP CoW CFG KV prefix sharing and bit-exact `float64` GPU loopback (`B=1` `SSIM = 1.0000`) (speculative loopback disabled by default after Gate 2B).
4. **Module 4 (Preemptive Scheduling)**: Batch-width-aware adaptive $k$-layer EDF preemption (with layer-aware Guard 3 slack), mid-DiT strict-quota VMM admission gate + deferral, `[B, D]` iteration-level multimodal AR microbatching with decode-only batch-invariant Triton GEMM/RMSNorm/SDPA, and 3-bucket causal Moore-Hodgson EDF/SRPT `GpuWaitQueueScheduler` (`memory_slack`, with `FCFS` for baselines).

## 3. Native CTest & Python Test Suites

- **C++17 CTest (`tests/cpp/`, 4 binaries)**: `test_tripool_vmm`, `test_runtime_transport`, `test_control_engine`, `test_c_api` — defined in `CMakeLists.txt` and compiled/executed in container `/tmp` by `deploy/kairos/scripts/16_osdi27_stage1_1gpu_gate.sh`.
- **Python pytest (`tests/python/`, 21 modules)**:
  - Core subsystems: `test_deploy_contracts`, `test_vmm_and_pager`, `test_kernels_cfg_loopback`, `test_models_adapters`, `test_worker_preemption`, `test_engine_cluster`, `test_bench_and_exactness`, `test_hw_profile_adaptation`.
  - Optimization, innovation & review-gate regressions: `test_flashgen_resonator_upgrades`, `test_commit1_opt_controls`, `test_innov1_batch_invariant`, `test_innov3_speculative_loopback`, `test_innov4_work_stealing_utility`, `test_innov5_copaging_affinity`, `test_branch2_3_probes`, `test_branch5_mmvet_judge`, `test_claude_review_branch1`, `test_guard3_layer_slack`, `test_resolution_aware_ar_routing`, `test_bursty_cv_workload`, `test_mot_concurrency_probe`.

## 4. Core Domain Glossary

| Term | Meaning |
| --- | --- |
| **CPTG** | Cross-Paradigm Transition Graph representing interleaved autoregressive (`AR` / `VLM`) and diffusion (`DiT` / `MMDiT`) turns within one session. |
| **`tight_mot`** | Mixture-of-Transformers architecture (`BAGEL-7B-MoT`) where understanding and generation share full multi-turn `NaiveCache` KV state (`main`, `cfg_text`, `cfg_img`). |
| **`bridge_mllm_dit`** | Bridge-coupled MLLM + MMDiT architecture (`InternVL-U`) where cross-paradigm state is a compact conditioning tensor bundle (`0.44 MiB` measured) rather than full VLM KV history. |
| **TriPool-VMM** | Dual-tier (`2 MiB` / `64 MiB`) CUDA VMM pool sharing one physical HBM pool across persistent KV (Arena-1), scoped transient VAE scratchpads (Arena-2), and drop-clean secondary expert weights (Arena-3). |
| **`expert_alpha`** | Fraction (`[0.0, 1.0]`) of secondary generation expert blocks currently mapped in GPU HBM on a worker. |
| **Path A / Path B** | `DualPathMorphRouter` transition choices: **Path A (`state_ship`)** transfers KV/bridge state over NCCL to a warm peer GPU; **Path B (`in_place_morph`)** streams missing expert weights over paced H2D (`NumaMemfdMirror`) in place. |
| **LECP CoW** | Longest Exact Causal Prefix Copy-on-Write KV sharing across CFG branches, avoiding ~50% multi-turn KV duplication with O(1) storage-pointer identity checks. |
| **FlashPrefix-CFG** | Two-pass `FA2` shared-prefix attention + fused Triton online-softmax `LSE` merge, gated by `should_use_flash_prefix_split` (`L_shared >= max(256, 1.5 * Q_len)` for `Q_len <= 2048`; `4 * Q_len` above). |
| **GpuInPlaceLoopback** | Zero-CPU `VAE -> uint8 -> Catmull-Rom PIL-exact bicubic resize -> ViT/VAE` loopback on GPU, eliminating PNG/PIL host round-trips across interleaved turns. |
| **Exactness Red Line** | Bit-exact `SHA256` for TriPool-VMM, Dual-Path Morphing, and Preemptive Scheduling, and zero-approximation equivalence (`100%` greedy AR match, `SSIM/PSNR/MAE_u8`, plus `MM-Vet`, `OWLv2` GenEval, and `CLIP`) for `FlashPrefix-CFG` and `GpuInPlaceLoopback`. |
| **`RunWindowOptions`** | Immutable per-suite execution window and think-time configuration dataclass passed to `MorphServeClusterEngine.run_suite(...)` so sweeps never mutate policy state in place. |
