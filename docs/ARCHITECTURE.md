# Crossfade v2 Architecture & Invariants

## 1. Strict Three-Plane Separation

Crossfade separates scheduling policy, GPU memory/transport systems code, and PyTorch model execution into three independently testable planes:

1. **Plane 1 — Control Plane (`cpp/control/` -> `libcrossfade_control.so`)**:
   - Pure C++17, zero third-party dependencies, zero JSON, zero exceptions, zero CUDA/OS symbols.
   - Owns **100% of online decision algorithms**:
     - `ClusterTopology` + `PerformanceAtlas`: 4-tier interconnect model (`kSelf`, `kIntraHalf`, `kInterSocket`, `kInterNode`) with separate single-pair bandwidth $R_{1\text{p}}$ and aggregate caps $C_\tau$, exact Eq. (3) two-stage flow-shop recurrence ($\eta \equiv 1.0$), and zero-knob physical TDM AR/DiT colocation stretch ($1 + \hat{t}_{\text{ar}}(B)/\max(\hat{t}_{\text{lay}}, D_{\text{ar}} - \hat{t}_{\text{ar}}(B))$).
     - `ClusterRouter`: zero-magic-constant dual-path crossover (Eq. 4 Path A state shipping vs. Path B local-hot / in-place morphing), live physical-domain in-flight P2P/H2D contention counters ($n_{\text{conc}}$), online RFC 6298 `cuMemMap` latency estimation, continuous physical placement (`alpha`, `min_kv_bytes`, `active_dit_height`), late-binding work-stealing via the same Eq. (4) latency-gain objective, per-half-node H2D timeline, and monotonic `telemetry_seq` ledger.
     - `GpuWaitQueue`: zero-tuned-parameter per-GPU wait queue (`kMemorySlack` / `kFcfs`) combining a 0-OOM memory-fit guard, exact Moore-Hodgson (1968) scheduling within feasible intact/broken-session buckets, and dimensionless self-scaled overdue anti-starvation ($t_{\text{now}} - d_j \ge d_j - e_j$).
     - `EdfScheduler`: zero-tuned-parameter RFC 6298 ($\alpha=1/8, \beta=1/4, K=4$) sub-step preemption scheduler with token-normalized segment/prefill estimators (`kLayer` / `kAttn` / `kMlp`), latest-safe-boundary yielding (Rule 1), deadline-precedence coalescing with leader safety and analytical $B_{\max}$ (Rule 2), and EDF prefill admission.
   - Exposed exclusively through `control_c_api.h` (`cf_router_*`, `cf_queue_*`, `cf_edf_*`).

2. **Plane 2 — Systems Runtime (`cpp/runtime/` -> `libcrossfade_runtime.so`)**:
   - Pure C++17 + dynamic `libcuda.so` (`dlopen`), zero scheduling policy dependencies, zero JSON, zero exceptions (explicit `Status` + `CF_ERR_OOM`).
   - Owns **TriPool-VMM** (`tripool_vmm.{h,cc}`), unified physical slab pool auto-sized from model structural metadata (`total_mirror_bytes` + $2 L \times 2\text{ MiB}$ AR demand) with live post-warmup driver reserve calibration, 1-super-page online fine-to-super coalescing hysteresis (`2 * sub_pages_`), and three dynamic arenas:
     - **Arena 1 (KV Cache)**: 2 MiB demand-paged contiguous VA regions with strictly demand-driven pure `(thinking, last_access_ns)` LRU eviction (zero watermarks or idle-time cliffs; zero-PCIe drop/recompute for text-only sessions, async pinned-host swap for image-bearing sessions; host pinned cache bounded by physical pool scale).
     - **Arena 2 (Scoped Transient / VAE)**: `CUDAPluggableAllocator` (`cf_alloc` / `cf_free`) transient `MemPool` unconditionally scoping VAE calls, releasing all free overflow (`SIZE_MAX`) on `ScopeEnd`, and unmapping synchronously after output cloning.
     - **Arena 3 (Generation Experts)**: 64 MiB (BAGEL) or 16 MiB (InternVL-U) super-handles with zero-D2H Drop-Clean eviction streamed asynchronously from NUMA-pinned `memfd` mirrors (`NumaMirror`) under per-PCIe-half-node `H2dLock`, reporting exact `cuMemMap + cuMemSetAccess` timing (`expert_map_ns`).
   - Owns `PeerTransport` (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`) and `PageBackend` (`CudaPageAdapter`, `HostMmapPageAdapter`).
   - Exposed exclusively through `runtime_c_api.h` (`cf_vmm_*`, `cf_mirror_*`, `cf_h2d_lock_*`, `cf_transport_*`, `cf_alloc`/`cf_free`).

3. **Plane 3 — Python Data & Orchestration Plane (`python/crossfade/`)**:
   - `_ffi.py`: pure `ctypes` binary bindings to both `.so` libraries; `CF_ERR_OOM` maps to `VmmOutOfMemoryError`.
   - `config.py` & `protocol.py`: 3 frozen orthogonal configs (`VmmConfig`, `PreemptConfig`, `ClusterConfig`) + typed 3-channel worker protocol (`main_q`, `preempt_q`, `xfer_q`).
   - `orchestrator.py` & `fleet.py`: thin async `CrossfadeOrchestrator` + AB-BA deadlock-free `StateShipper` (`min < max` rank locking) + `WorkerFleet` (`InMemoryFleet`, `LocalMpFleet`, `MultiNodeTcpFleet`).
   - `runtime/`: `TriPoolVmm`/`VmmKvCache`/`ExpertPager` (`vmm.py`), model-agnostic `HbmBudgetManager` (`memory.py`), `PreemptionController` (`preempt.py`), and `ModelWorker` (`worker.py`).
   - `models/`: narrow `ModelBackend` protocol implemented directly by `BagelBackend` (`tight_mot`), `InternVLUBackend` (`bridge_mllm_dit`), and `SyntheticBackend`. Upstream `vllm`/`vllm_omni` imports are strictly quarantined to `models/vllm_quarantine.py`.
   - `kernels/`: lossless enablers E1 (`lecp_cache.py`), E2 (`gpu_loopback.py`), and E3 (`batch_invariant.py`, enabled by default for bit-exact AR coalescing up to `B=16`).

## 2. External Evaluation Separation (`eval/`)

Benchmark baselines (`eval/baselines.py`), Interleaved-Bench v2 workloads (`eval/workloads.py`), offline SLO/CDF/goodput aggregation (`eval/metrics.py`), exactness scoring (`eval/exactness.py`), and CLI runners (`eval/runners/`) live outside `python/crossfade/` and consume only public core interfaces.

## 3. Core System Invariants

- **Library Isolation**: `ldd libcrossfade_control.so` never references `libcrossfade_runtime.so` or CUDA; `ldd libcrossfade_runtime.so` never references `libcrossfade_control.so`.
- **Zero-Copy Quarantine**: Only `python/crossfade/models/vllm_quarantine.py` may import `vllm` or `vllm_omni`.
- **Deadlock-Free Transfers**: `StateShipper` acquires transfer locks strictly in ascending rank order (`min(src, dst) < max(src, dst)`) with bounded peer-settle timeouts.
- **Zero-Allocation Arena-2 Unmap**: `HbmBudgetManager.scoped_vae_call` clones outputs out of Arena 2, runs `gc.collect()`, and synchronizes before `cf_vmm_scope_end`.
- **Immutable Paper Ledger**: `results/` is strictly read-only and never modified during code refactors.
