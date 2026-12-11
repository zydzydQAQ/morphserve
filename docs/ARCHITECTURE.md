# Crossfade Architecture & Invariants

## 1. Three Orthogonal Technical Pillars

Crossfade unifies multimodal understanding (AR) and diffusion generation (DiT) serving across **three orthogonal physical axes** — **Time (T1)**, **Space (T2)**, and **Fabric (T3)** — with zero workload-fitted heuristic knobs:

1. **T1 — Time (Sub-Step Preemption, Anti-Phase Coalescing & Queueing)**:
   - Hierarchical arithmetic-invariant DiT preemption (`post_layer` + `post_attention_layernorm` sublayer hook for `BAGEL`; block/step hooks for `InternVL-U`), RFC 6298 ($\alpha=1/8, \beta=1/4, K=4$) online token-normalized estimators, latest-safe-boundary yielding (Rule 1), deadline-precedence $[B, d]$ coalescing with leader safety and analytical $B_{\max}$ (Rule 2), EDF prefill admission, genuine per-token KV-cached AR stepping across both `BAGEL` and `InternVL-U`, `WAKE_AR` zero-delay idle wakeup, and zero-knob Moore-Hodgson `GpuWaitQueue`.
2. **T2 — Space (TriPool-VMM Unified Virtual Memory & Zero-Knob Quota Closure)**:
   - Dual-tier physical slab pool ($P_f = 2\text{ MiB}$, auto-derived $P_s \in \{2, 4, 8, 16, 32, 64\}\text{ MiB}$ keeping slab alignment padding $\le 12.5\%$, yielding `64 MiB` for `BAGEL` and `16 MiB` for `InternVL-U`) unifying Arena-1 demand-paged KV (pure `(thinking, last_access_ns)` LRU, zero watermarks, cost-aware text drop vs. image swap), Arena-2 Scoped-VAE (`CUDAPluggableAllocator` covering both encode and decode), and Arena-3 Drop-Clean experts, with CoW 3-way CFG prefix sharing (`SharedPrefixCache`), Lazy NUMA `memfd` Mirror (`NumaMirror`), and Half-Node H2D Pacing (`H2dLock`) as intrinsic T2 components.
   - Strict additive NVML quota closure: post-warmup calibration measures live driver reserve $R_{\text{drv}}$ and PyTorch working-set peak $W_{\text{pt,need}}$, shrinks C++ `TriPoolVMM` via `SetMaxPoolBytes` when needed, and sets PyTorch's baseline fraction so $R_{\text{drv}} + \text{pt\_cap} + M_{\text{vmm,max}} \equiv M_{\text{quota}}$ holds by construction.
3. **T3 — Fabric (Contention-Aware Dual-Path Routing & Late-Binding Work-Stealing)**:
   - Physical-domain live contention counters ($n_{\text{conc}}$) with separate single-pair bandwidth $R_{1\text{p}}$ and aggregate caps $C_\tau$ across 4 interconnect tiers (`kSelf`, `kIntraHalf`, `kInterSocket`, `kInterNode`), exact Eq. (3) two-stage flow-shop recurrence ($\eta \equiv 1.0$), zero-knob TDM AR/DiT colocation stretch, online RFC 6298 `cuMemMap` timing, unified Eq. (4) crossover ($\gamma \equiv 1.0$), late-binding work-stealing, and deadlock-free ascending-rank P2P state shipping (`min(src, dst) < max(src, dst)`).
4. **Lossless Implementation Guarantees**:
   - `float64` GPU loopback (`gpu_loopback.py`, bit-exact to Pillow bicubic) and default batch-invariant Triton decode (`batch_invariant.py`, `B = 1..16`).

## 2. Strict Three-Plane Separation

Crossfade separates scheduling policy, GPU memory/transport systems code, and PyTorch model execution into three independently testable planes:

1. **Plane 1 — Control Plane (`cpp/control/` -> `libcrossfade_control.so`)**:
   - Pure C++17, zero third-party dependencies, zero JSON, zero exceptions, zero CUDA/OS symbols.
   - Owns **100% of online decision algorithms**: `ClusterTopology`, `PerformanceAtlas`, `ClusterRouter`, `GpuWaitQueue`, and `EdfScheduler`.
   - Exposed exclusively through `control_c_api.h` (`cf_router_*`, `cf_queue_*`, `cf_edf_*`).

2. **Plane 2 — Systems Runtime (`cpp/runtime/` -> `libcrossfade_runtime.so`)**:
   - Pure C++17 + dynamic `libcuda.so` (`dlopen`), zero scheduling policy dependencies, zero JSON, zero exceptions (explicit `Status` + `CF_ERR_OOM`).
   - Owns **TriPool-VMM** (`tripool_vmm.{h,cc}`) with shrinkable `SetMaxPoolBytes`, 1-super-page online fine-to-super coalescing hysteresis (`2 * sub_pages_`), `NumaMirror`, `H2dLock`, `PeerTransport` (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`), and `PageBackend` (`CudaPageAdapter`, `HostMmapPageAdapter`).
   - Exposed exclusively through `runtime_c_api.h` (`cf_vmm_*`, `cf_mirror_*`, `cf_h2d_lock_*`, `cf_transport_*`, `cf_alloc`/`cf_free`).

3. **Plane 3 — Python Data & Orchestration Plane (`python/crossfade/`)**:
   - `_ffi.py`: pure `ctypes` binary bindings to both `.so` libraries; `CF_ERR_OOM` maps to `VmmOutOfMemoryError`.
   - `config.py` & `protocol.py`: 3 frozen orthogonal configs (`VmmConfig`, `PreemptConfig`, `ClusterConfig`) + typed 3-channel worker protocol (`main_q`, `preempt_q`, `xfer_q`).
   - `orchestrator.py` & `fleet.py`: thin async `CrossfadeOrchestrator`, decomposed `StateShipper` (chunked streaming + packed NCCL), and `WorkerFleet` (`InMemoryFleet`, `LocalMpFleet`, `MultiNodeTcpFleet`).
   - `runtime/`: `TriPoolVmm`/`VmmKvCache`/`ExpertPager` (`vmm.py`), model-agnostic `HbmBudgetManager` (`memory.py`), `PreemptionController` (`preempt.py`), and `ModelWorker` (`worker.py`).
   - `models/`: narrow `ModelBackend` protocol implemented directly by `BagelBackend` (`tight_mot`), `InternVLUBackend` (`bridge_mllm_dit`), and `SyntheticBackend`. Upstream `vllm`/`vllm_omni` imports are strictly quarantined to `models/vllm_quarantine.py`.
   - `kernels/`: CoW CFG prefix cache & lossless FA2 attention (`lecp_cache.py`, `cfg_prefix_attn.py`), bit-exact GPU loopback (`gpu_loopback.py`), and default batch-invariant decode (`batch_invariant.py`).

## 3. External Evaluation & Baseline Isolation (`eval/`, `baselines/`)

Crossfade LOO ablation presets (`eval/baselines.py`), Interleaved-Bench v2 workloads (`eval/workloads.py`), offline SLO/CDF/goodput aggregation (`eval/metrics.py`), exactness scoring (`eval/exactness.py`), and CLI runners (`eval/runners/`) live outside `python/crossfade/`. All external comparison baselines live strictly isolated under `baselines/` with zero Crossfade engine imports (enforced by `tests/python/test_baseline_isolation.py`).

## 4. Core System Invariants

- **Library Isolation**: `ldd libcrossfade_control.so` never references `libcrossfade_runtime.so` or CUDA; `ldd libcrossfade_runtime.so` never references `libcrossfade_control.so`.
- **Zero-Copy Quarantine**: Only `python/crossfade/models/vllm_quarantine.py` may import `vllm` or `vllm_omni`.
- **Additive Quota Closure**: Under any `gpu_memory_quota_mib > 0`, post-warmup calibration locks $R_{\text{drv}} + \text{pt\_cap} + M_{\text{vmm,max}} \equiv M_{\text{quota}}$ and shrinks idle/tail VMM slabs immediately.
- **Deadlock-Free Transfers**: `StateShipper` acquires transfer locks strictly in ascending rank order (`min(src, dst) < max(src, dst)`) with bounded peer-settle timeouts.
- **Zero-Allocation Arena-2 Unmap**: `HbmBudgetManager.scoped_vae_call` clones outputs out of Arena 2, runs `gc.collect()`, and synchronizes before `cf_vmm_scope_end`.
- **Immutable Paper Ledger**: `results/` is strictly read-only and never modified during code refactors.
