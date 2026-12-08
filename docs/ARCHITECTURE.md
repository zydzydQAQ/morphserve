# Crossfade v2 Architecture & Invariants

## 1. Strict Three-Plane Separation

Crossfade separates scheduling policy, GPU memory/transport systems code, and PyTorch model execution into three independently testable planes:

1. **Plane 1 — Control Plane (`cpp/control/` -> `libcrossfade_control.so`)**:
   - Pure C++17, zero third-party dependencies, zero JSON, zero exceptions, zero CUDA/OS symbols.
   - Owns **100% of online decision algorithms**:
     - `ClusterTopology` + `PerformanceAtlas`: 4-tier interconnect model (`kSelf`, `kIntraHalf`, `kInterSocket`, `kInterNode`), exact pipeline-overlap flow-shop recurrence, and 3D morph/colocation latency tables.
     - `ClusterRouter`: dual-path crossover (Path A state shipping vs. Path B in-place expert morphing), Guard 1 (+512 MiB busy-peer KV headroom), Guard 2 (2.0 s hot-peer hysteresis), Guard 3 (fabric-tier & 128 MiB cross-node state cap), late-binding work-stealing, per-half-node H2D timeline, monotonic `telemetry_seq` ledger, and causal round-trip `gamma` tracking.
     - `GpuWaitQueue`: memory-slack / EDF / aging / bypass-cap per-GPU scheduling.
     - `EdfScheduler`: adaptive `k`-layer chunking and EDF microbatch partitioning (Algorithm 1).
   - Exposed exclusively through `control_c_api.h` (`cf_router_*`, `cf_queue_*`, `cf_edf_*`).

2. **Plane 2 — Systems Runtime (`cpp/runtime/` -> `libcrossfade_runtime.so`)**:
   - Pure C++17 + dynamic `libcuda.so` (`dlopen`), zero scheduling policy dependencies, zero JSON, zero exceptions (explicit `Status` + `CF_ERR_OOM`).
   - Owns **TriPool-VMM** (`tripool_vmm.{h,cc}`), unified physical slab pool divided dynamically across:
     - **Arena 1 (KV Cache)**: 2 MiB demand-paged contiguous VA regions with async pinned-host swap-out/swap-in and direct host-swap zero-copy views.
     - **Arena 2 (Scoped Transient / VAE)**: `CUDAPluggableAllocator` (`cf_alloc` / `cf_free`) transient `MemPool` unmapped synchronously after output cloning.
     - **Arena 3 (Generation Experts)**: 64 MiB (BAGEL) or 16 MiB (InternVL-U) super-handles streamed asynchronously from NUMA-pinned `memfd` mirrors (`NumaMirror`) under per-PCIe-half-node `H2dLock`.
   - Owns `PeerTransport` (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`) and `PageBackend` (`CudaPageAdapter`, `HostMmapPageAdapter`).
   - Exposed exclusively through `runtime_c_api.h` (`cf_vmm_*`, `cf_mirror_*`, `cf_h2d_lock_*`, `cf_transport_*`, `cf_alloc`/`cf_free`).

3. **Plane 3 — Python Data & Orchestration Plane (`python/crossfade/`)**:
   - `_ffi.py`: pure `ctypes` binary bindings to both `.so` libraries; `CF_ERR_OOM` maps to `VmmOutOfMemoryError`.
   - `config.py` & `protocol.py`: 3 frozen orthogonal configs (`VmmConfig`, `PreemptConfig`, `ClusterConfig`) + typed 3-channel worker protocol (`main_q`, `preempt_q`, `xfer_q`).
   - `orchestrator.py` & `fleet.py`: thin async `CrossfadeOrchestrator` + AB-BA deadlock-free `StateShipper` (`min < max` rank locking) + `WorkerFleet` (`InMemoryFleet`, `LocalMpFleet`, `MultiNodeTcpFleet`).
   - `runtime/`: `TriPoolVmm`/`VmmKvCache`/`ExpertPager` (`vmm.py`), model-agnostic `HbmBudgetManager` (`memory.py`), `PreemptionController` (`preempt.py`), and `ModelWorker` (`worker.py`).
   - `models/`: narrow `ModelBackend` protocol implemented directly by `BagelBackend` (`tight_mot`), `InternVLUBackend` (`bridge_mllm_dit`), and `SyntheticBackend`. Upstream `vllm`/`vllm_omni` imports are strictly quarantined to `models/vllm_quarantine.py`.
   - `kernels/`: lossless enablers E1 (`lecp_cache.py`), E2 (`gpu_loopback.py`), and E3 (`batch_invariant.py`).

## 2. External Evaluation Separation (`eval/`)

Benchmark baselines (`eval/baselines.py`), Interleaved-Bench v2 workloads (`eval/workloads.py`), offline SLO/CDF/goodput aggregation (`eval/metrics.py`), exactness scoring (`eval/exactness.py`), and CLI runners (`eval/runners/`) live outside `python/crossfade/` and consume only public core interfaces.

## 3. Core System Invariants

- **Library Isolation**: `ldd libcrossfade_control.so` never references `libcrossfade_runtime.so` or CUDA; `ldd libcrossfade_runtime.so` never references `libcrossfade_control.so`.
- **Zero-Copy Quarantine**: Only `python/crossfade/models/vllm_quarantine.py` may import `vllm` or `vllm_omni`.
- **Deadlock-Free Transfers**: `StateShipper` acquires transfer locks strictly in ascending rank order (`min(src, dst) < max(src, dst)`) with bounded peer-settle timeouts.
- **Zero-Allocation Arena-2 Unmap**: `HbmBudgetManager.scoped_vae_call` clones outputs out of Arena 2, runs `gc.collect()`, and synchronizes before `cf_vmm_scope_end`.
- **Immutable Paper Ledger**: `results/` is strictly read-only and never modified during code refactors.
