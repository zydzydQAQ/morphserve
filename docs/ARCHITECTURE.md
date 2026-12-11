# Crossfade Architecture & Invariants

## 1. Three Orthogonal Technical Pillars

Crossfade unifies multimodal understanding (AR) and diffusion generation (DiT) serving across **three orthogonal physical axes** — **Time (T1)**, **Space (T2)**, and **Fabric (T3)** — with zero workload-fitted heuristic knobs:

1. **T1 — Time (Sub-Step Preemption, Anti-Phase Coalescing & Queueing)**:
   - Hierarchical arithmetic-invariant DiT preemption (`post_layer` + `post_attention_layernorm` sublayer hook for `BAGEL`; block/step hooks for `InternVL-U`), RFC 6298 ($\alpha=1/8, \beta=1/4, K=4$) online token-normalized estimators, latest-safe-boundary yielding (Rule 1), deadline-precedence $[B, d]$ coalescing with leader safety and analytical $B_{\max}$ (Rule 2), EDF prefill admission, genuine per-token KV-cached AR stepping across both `BAGEL` and `InternVL-U`, `WAKE_AR` zero-delay idle wakeup, and zero-knob Moore-Hodgson `GpuWaitQueue`.
2. **T2 — Space (TriPool-VMM Unified Virtual Memory & Zero-Knob Quota Closure)**:
   - Dual-tier physical slab pool ($P_f = 2\text{ MiB}$, auto-derived $P_s \in \{2, 4, 8, 16, 32, 64\}\text{ MiB}$ keeping slab alignment padding $\le 12.5\%$, yielding `64 MiB` for `BAGEL` and `16 MiB` for `InternVL-U`) unifying Arena-1 demand-paged KV (pure `(thinking, last_access_ns)` LRU, zero watermarks, cost-aware text drop vs. image swap), Arena-2 Scoped-VAE (`CUDAPluggableAllocator` backed by exported `cf_alloc`/`cf_free`, covering both encode and decode), and Arena-3 Drop-Clean experts, with CoW 3-way CFG prefix sharing (`SharedPrefixCache`), Lazy NUMA `memfd` Mirror (`NumaMirror`), and Half-Node H2D Pacing (`H2dLock`) as intrinsic T2 components.
   - Strict additive NVML quota closure: post-warmup calibration measures live driver reserve $R_{\text{drv}}$ and PyTorch working-set peak $W_{\text{pt,need}}$, shrinks C++ `TriPoolVMM` via `SetMaxPoolBytes` when needed, and sets PyTorch's baseline fraction so $R_{\text{drv}} + \text{pt\_cap} + M_{\text{vmm,max}} \equiv M_{\text{quota}}$ holds by construction.
3. **T3 — Fabric (Contention-Aware Dual-Path Routing & Late-Binding Work-Stealing)**:
   - Physical-domain live contention counters ($n_{\text{conc}}$) with separate single-pair bandwidth $R_{1\text{p}}$ and aggregate caps $C_\tau$ across 4 interconnect tiers (`kSelf`, `kIntraHalf`, `kInterSocket`, `kInterNode`), exact Eq. (3) two-stage flow-shop recurrence ($\eta \equiv 1.0$), zero-knob TDM AR/DiT colocation stretch, online RFC 6298 `cuMemMap` timing, unified Eq. (4) crossover ($\gamma \equiv 1.0$), late-binding work-stealing, and deadlock-free ascending-rank P2P state shipping (`min(src, dst) < max(src, dst)`).
4. **Lossless Implementation Guarantees**:
   - `float64` GPU loopback (`runtime/kernels.py`, bit-exact to Pillow bicubic) and default batch-invariant Triton decode (`runtime/kernels.py`, `B = 1..16`).

## 2. Two-Plane Deep-Module Separation

Crossfade cleanly separates **C++17 Control & VMM Systems** (`include/crossfade/` + `src/crossfade/`) from the **Flat Python Data Plane** (`runtime/`), connected directly via two isolated `pybind11` extensions (`_control` and `_vmm`):

1. **C++17 Control Plane (`include/crossfade/control/`, `src/crossfade/control/` -> `libcrossfade_control.a` + `_control*.so`)**:
   - Pure C++17, zero third-party dependencies beyond `pybind11` in `bindings.cc`, zero JSON, zero CUDA/OS symbols.
   - Owns **100% of online decision algorithms**: `ClusterTopology`, `PerformanceAtlas`, `ClusterRouter`, `GpuWaitQueue`, and `EdfScheduler`.
   - Exposed directly to Python via `crossfade.control_ext()` (`_control.ClusterRouter`, `_control.GpuWaitQueue`, `_control.EdfScheduler`) with zero intermediate `ctypes` wrappers.

2. **C++17 VMM & Transport Systems (`include/crossfade/vmm/`, `src/crossfade/vmm/` -> `libcrossfade_vmm.a` + `_vmm*.so`)**:
   - Pure C++17 + dynamic `libcuda.so` (`dlopen`), zero scheduling policy dependencies, zero JSON, explicit `Status` + `CF_ERR_OOM` mapped cleanly to Python `VmmOutOfMemoryError`.
   - Owns **TriPool-VMM** (`tripool_vmm.{h,cc}`) with shrinkable `SetMaxPoolBytes`, 1-super-page online fine-to-super coalescing hysteresis (`2 * sub_pages_`), `NumaMirror`, `H2dLock`, `PeerTransport` (`NcclPeerAdapter`, `TcpPeerAdapter`, `InMemoryPeerAdapter`), and `PageBackend` (`CudaPageAdapter`, `HostMmapPageAdapter`).
   - Exposed via `crossfade.vmm_ext()` (`_vmm`) and exports `extern "C"` symbols `cf_alloc` / `cf_free` directly from `_vmm*.so` for PyTorch `CUDAPluggableAllocator`.

3. **Python Data & Orchestration Plane (`runtime/` -> package `crossfade`)**:
   - Flat 15-module layout with zero nested sub-packages (`pyproject.toml` maps `crossfade = "runtime"`; zero-install `bench/` and `tests/` use `_FunctionalLayoutFinder`).
   - `config.py`, `protocol.py`, `telemetry.py`: 3 frozen orthogonal configs (`VmmConfig`, `PreemptConfig`, `ClusterConfig`), typed 3-channel worker protocol (`main_q`, `preempt_q`, `xfer_q`), NVML poller, and percentile/OOM helpers.
   - `vmm.py`, `memory.py`, `preempt.py`, `worker.py`: `TriPoolVmm`/`VmmKvCache`/`ExpertPager`, model-agnostic `HbmBudgetManager`, `PreemptionController`, and `ModelWorker`.
   - `orchestrator.py`, `fleet.py`: async `CrossfadeOrchestrator` (calling `_control.ClusterRouter` and `_control.GpuWaitQueue` directly), decomposed `StateShipper` (chunked streaming + packed NCCL), and `WorkerFleet` (`InMemoryFleet`, `LocalMpFleet`, `MultiNodeTcpFleet`).
   - `kernels.py`: CoW CFG prefix cache + lossless FA2 attention (`SharedPrefixCache`, `cfg_prefix_flash_attn`), bit-exact `float64` GPU loopback, and default batch-invariant decode.
   - `vllm_bridge.py`: strict single-file quarantine for upstream `vllm` / `vllm_omni` imports.
   - `bagel.py`, `bagel_interceptor.py`, `internvl_u.py`: direct implementations of the `ModelBackend` protocol (`tight_mot` and `bridge_mllm_dit`) plus `SyntheticBackend` in `worker.py`.

## 3. Evaluation Harness & Baseline Isolation (`bench/`, `bench/baselines/`)

All experimental tooling lives outside `runtime/`:

- `bench/policies.py`: 18 canonical Crossfade & LOO ablation presets + unified `compute_quota_config` / `verify_quota_budget`.
- `bench/workloads.py`, `bench/metrics.py`, `bench/exactness.py`: Interleaved-Bench v2 suites, trace synthesis, joint AR/DiT SLO aggregation, and exactness scoring.
- `bench/cli.py` & `bench/t1_robustness.py`: unified runner for single-node (`bagel`, `internvl_u`, `synthetic`), 2x8 multi-node (`master`/`worker`/`routing_check`), and T1 analytical sensitivity sweeps.
- `bench/baselines/`: external comparison baselines (`monolithic.py`, `prism.py`, `static_fission.py`, `tetriserve.py`, `vllm_omni.py`) built over shared `harness.py` (`BaselineRpcPool` with optional urgent AR queue, `KvCpuSwapStore`), `multinode_pool.py`, `vanilla_models.py`, `kvcached_store.py`, and `tetriserve_bridge.py`. Strictly isolated from Crossfade's engine (only `crossfade.protocol` and `crossfade.telemetry` may be imported; enforced by AST test in `tests/test_baselines.py`).

## 4. Core System Invariants

- **Bidirectional C++ Isolation**: `ldd _control*.so` never links `_vmm`, CUDA, or NCCL; `ldd _vmm*.so` never links `_control`; `nm -D _vmm*.so` exports `cf_alloc` and `cf_free`.
- **Single-File `vllm` Quarantine**: Only `runtime/vllm_bridge.py` may import `vllm` or `vllm_omni` (enforced by AST test in `tests/test_baselines.py`).
- **Strict Baseline Isolation**: Files under `bench/baselines/` never import Crossfade engine modules (enforced by AST test in `tests/test_baselines.py`).
- **Additive Quota Closure**: Under any `gpu_memory_quota_mib > 0`, post-warmup calibration locks $R_{\text{drv}} + \text{pt\_cap} + M_{\text{vmm,max}} \equiv M_{\text{quota}}$ and shrinks idle/tail VMM slabs immediately.
- **Deadlock-Free Transfers**: `StateShipper` acquires transfer locks strictly in ascending rank order (`min(src, dst) < max(src, dst)`) with bounded peer-settle timeouts.
- **Zero-Allocation Arena-2 Unmap**: `HbmBudgetManager.scoped_vae_call` clones outputs out of Arena 2, runs `gc.collect()`, and synchronizes before `vmm.scope_end()`.
- **Immutable Paper Ledger**: `results/` stores only the 100 SSOT-verified JSON artifacts (plus `README.md` and `BASELINE_LOCK.sha256.json`) driving the OSDI '27 manuscript.
