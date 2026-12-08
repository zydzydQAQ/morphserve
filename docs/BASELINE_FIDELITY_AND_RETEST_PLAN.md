# Baseline Fidelity & Retest Plan (OSDI '27 Revision)

This document records the **10 locked decisions** governing strict baseline fidelity, zero Crossfade optimization leakage, and the two-wave experimental retest plan on `morphserve` branch `1209` (Crossfade v2 three-plane architecture).

---

## 1. Global Hard Isolation Contract

1. **Dedicated Package (`baselines/`)**:
   - Every baseline system lives under `baselines/` with independent orchestration, worker loops, memory management, and communication.
   - Enforced by an automated AST static-analysis gate (`tests/test_baseline_isolation.py`): **zero imports** from `crossfade.orchestrator`, `crossfade.runtime.*`, `crossfade.kernels.*`, `crossfade.models.bagel*`, `crossfade.models.internvl_u`, `crossfade.fleet`, or `crossfade._ffi`.
   - Shared surface is restricted strictly to:
     - Immutable evaluation harness: `eval/workloads.py`, `eval/metrics.py`
     - Neutral wire/metric dataclasses and NVML telemetry: `crossfade.protocol`, `crossfade.telemetry`
     - Neutral upstream model loader (`baselines/common/vanilla_models.py`): stock `vllm_omni` `BagelPipeline` (applying **only** the symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc`/`post_layernorm` crash fix) and stock `InternVLUPipeline` (offline `timm`/`transformers` compatibility shims only).
2. **Stock Execution Parity**:
   - All baselines execute stock `pipe.bagel.generate_text(...)`, `pipe.bagel.generate_image(...)`, and stock `NaiveCache` (or stock `InternVLUPipeline`) without `BagelExecutionInterceptor`, `VmmKvCache`, `TriPoolVmm`, `ExpertPager`, `HbmBudgetManager` Scoped-VAE, `PreemptionController` EDF microbatching, `ControlRouter`, `GpuWaitQueueScheduler` (`memory_slack`), CoW CFG, GPU loopback, or NUMA/H2D pacing.
3. **Removed Hybrid / Synthetic Baselines**:
   - `Prism-WT` (frankenstein merge of Prism + TetriServe inside Crossfade's engine) is **split** into standalone `Prism` and standalone `TetriServe`.
   - `Prism-WT + Queue` (grafting Crossfade's `memory_slack` queue onto an external baseline) is **removed**; queueing is isolated via Crossfade's `-Queue` LOO ablation and contrasted directly against TetriServe's own deadline-aware DP scheduler and Prism's KVPR scheduler.
   - Synthetic `twostage_shm` is **removed** and replaced by official upstream `vLLM-Omni` (`deploy/bagel.yaml`, 4×2-GPU `SharedMemoryConnector`).

---

## 2. Locked Baseline Matrix

### 2.1 Open-Source External Systems (Faithful to Upstream Source Code)

| Baseline | Upstream Repo / Citation | Faithful Implementation Specification |
| --- | --- | --- |
| **`vLLM-Omni`** | `vllm-project/vllm-omni` (`0.30.0` installed in Kairos image); `arXiv:2602.02204`, `arXiv:2610.09307` | Directly invokes upstream `AsyncOmni` / `Omni`: (a) **Main E2E**: official `deploy/bagel_single_stage.yaml` across `8 × 1-GPU` replicas with non-blocking async session dispatch (fixes v2 blocking `think_time` sleep & static `i % N` sharding); (b) **2-Stage SHM Verification**: official `deploy/bagel.yaml` across `4 × 2-GPU` pairs using upstream `SharedMemoryConnector`. Applies only the symmetric ViT crash fix. |
| **`Prism`** | `ovg-project/kvcached` (vendored under `third_party/kvcached/`); OSDI '26 (`arXiv:2505.04021`) | Compiles and calls upstream `kvcached.vmm_ops` (uniform **2 MiB** `cuMemCreate`/`cuMemMap`/`cuMemRelease` CUDA VMM ballooning) to back vanilla `NaiveCache` KV slabs, paired with faithful OSDI '26 **global KVPR (KV Pressure Ratio) placement** and **local idle/pressure KV eviction** returning 2 MiB physical pages to CUDA. Non-preemptive during DiT; zero 64 MiB super-handles, zero Scoped-VAE, zero expert morphing. |
| **`TetriServe`** | `DiT-Serving/TetriServe` (vendored under `third_party/tetriserve/`); ASPLOS '26 (`arXiv:2510.01565`) | Directly reuses upstream `DiT-Serving/TetriServe`'s **Round-Based Deadline-Aware DP (group-knapsack) scheduler**, executing step-boundary pause/resume on vanilla PyTorch/`NaiveCache`. Arriving AR turns are scheduled as deadline-urgent whole-turn jobs at round/step boundaries by TetriServe's scheduler. For **Step-Level Sequence Parallelism (SP)**, empirically probe upstream BAGEL Ulysses `SP in {1, 2, 4}` on `1×8` PCIe A100 in Wave 0 and feed measured per-step latencies into TetriServe's DP cost model; if upstream BAGEL SP does not support multi-turn KV / errors out, transparently fall back to `SP = 1` and disclose the probe result. Zero VMM. |

### 2.2 Architectural & Control Baselines (Faithful Pure-PyTorch Implementations)

| Baseline | Scope | Faithful Implementation Specification |
| --- | --- | --- |
| **`Mono-DP`** | `InternVL-U` (40 GB / 12 GiB) & Exactness reference | Standalone `N × 1-GPU` data-parallel colocation, stock `NaiveCache`, simple least-loaded sticky placement, strict per-GPU `FCFS`, non-preemptive, no KV swap. |
| **`Mono-KVSwap`** | Core 6-policy matrix (BAGEL 40 GB / 35 GiB / `2×8` / Think-Time / `b=2`) | `Mono-DP` + **pure PyTorch pinned-CPU KV swap**: proactively offloads idle session KV during `think_time` and reactively evicts oldest unpinned idle KV on HBM watermark / pre-OOM retry via `tensor.to("cpu", non_blocking=True)` + `del` + `torch.cuda.empty_cache()`. Zero `cuMemMap` / VMM. |
| **`Static-Fission`** / **`Static-Fis.+Swap`** | Core 6-policy (`4U:4G`), Phase-Shift (`2U:6G`, `4U:4G`, `6U:2G`), `InternVL-U`, `2×8` | **Genuine dormant weight unloading**: BAGEL Und ranks unload `moe_gen` (`12.21 GiB`); InternVL-U Und ranks unload `generation_decoder` + `vae` and Gen ranks unload `vlm`. Plain `torch.distributed` NCCL P2P (`send`/`recv`) for KV/bridge shipping (no Crossfade `DirectNcclMesh` / Topology Atlas). Per-pool least-loaded + strict `FCFS`, non-preemptive; `+Swap` uses pure PyTorch pinned-CPU KV swap. |
| **`Naive-Offload`** | Fig. 8(c) Host DRAM & `InternVL-U` 12 GiB | `diffusers`-style synchronous PyTorch CPU parameter offload: private CPU copy per GPU worker, synchronous `.to(device)` before DiT and `.to("cpu")` + `torch.cuda.empty_cache()` after DiT. Zero NUMA mirror, zero H2D pacer, zero VMM. |
| **`Graceful-Adm`** | Fig. 9(a) `InternVL-U` 12 GiB | Standalone `Mono-DP` + pre-admission HBM headroom check rejecting arriving sessions (`status="rejected"`) when capacity is insufficient, achieving 0 OOM at the cost of reduced completion rate. |

---

## 3. Retest Matrix & Two-Wave Execution Plan

### 3.1 Anchors & Reused Artifacts
- **SLO Anchor**: Retain Table 1 `OperatorSloProfile` (BAGEL AR TPOT `101.4 ms`, DiT `14.92 s` / `57.22 s`; InternVL-U `88.0 ms`, `7.48 s` / `21.37 s`). Verify Crossfade v2 solo `T_0` drift in Wave 0 (`1×1 GPU`).
- **Reused (0 re-runs)**:
  - **G1 (`motivation/`)**: Hardware topology, VMM granularity sweep, Green Context SM split, CUDA Graph 1024² microbenchmark, solo profiles.
  - **Table 3 (`other/microbenchmarks/`)**: Isolated `1×1` / `1×8` subsystem microbenchmarks.
  - **MM-Vet 218 Qwen3-1.7B judge** & active-morph bit-exactness checks.

### 3.2 Wave 0 — Build, Isolation Gate & PCIe SP Probe
1. **`1×1 GPU` Compile + Test + Smoke Gate** (`deploy_build.sh --mode stage`):
   - Compiles Crossfade C++ `.so` (`libcrossfade_control.so`, `libcrossfade_runtime.so`) and vendored `ovg-project/kvcached` (`kvcached.vmm_ops`) inside existing container `/tmp` -> immutable `builds/<sha>/`.
   - Runs `test_control`, `test_runtime`, full `pytest` including `tests/test_baseline_isolation.py`.
   - Runs `1×1 GPU` real-weight smoke for Crossfade v2 (`T_0` check) + `vLLM-Omni` (`AsyncOmni`), `Prism` (`kvcached`), `TetriServe`, `Mono-KVSwap`, `Naive-Offload`, `Graceful-Adm`.
2. **`1×8 GPU` Short Probe**:
   - Probes upstream `vllm-omni 0.30.0` BAGEL Ulysses Sequence Parallelism (`SP in {1, 2, 4}`) on PCIe A100 for TetriServe's DP cost model (and verifies `Static-Fis.+Swap` NCCL + `vLLM-Omni` 4×2-GPU `bagel.yaml`).

### 3.3 Wave 1 — Core Paper Figures (Same-Build + Same-Node Crossfade v2 + Faithful Baselines, ~104 runs)

| Group | Paper Target | Scope & Policies | Est. Runs |
| --- | --- | --- | --- |
| **G2** | §6.2 Fig. 6 (`rate_scale` 40 GB) | 6 core policies (`Crossfade`, `vLLM-Omni`, `Prism`, `TetriServe`, `Mono-KVSwap`, `Static-Fis.+Swap`) × 6 QPS (`0.15..1.10`) + 2 extra seeds (`2027, 2028`) at `q=0.40` + official `vLLM-Omni 2-stage (bagel.yaml, 4×2-GPU)` at `q=0.15, 0.40` | **46** |
| **G4-PS** | §6.3 Fig. 7 (`phase_shift` 360 s `q=0.80`) | 6 policies (`Crossfade`, `Prism`, `TetriServe`, `6U:2G+Swap`, `4U:4G+Swap`, `2U:6G+Swap`) | **6** |
| **G5-LOO** | §6.4 Fig. 8 (`ablation_study` 40 GB `q=0.40`) | Crossfade v2 9-arm LOO (`Full` reused from G2) + `Naive-Offload` Host DRAM | **10** |
| **G7** | §6.6 Fig. 9(c) (`35 GiB` `rate_scale` + C2 LOO) | 5 quota policies (`Crossfade`, `Prism`, `TetriServe`, `Mono-KVSwap`, `Static-Fis.+Swap`) × 4 QPS (`0.20, 0.40, 0.80, 1.10`) + `q=0.80` 6-arm C2 LOO (`Uni-2MiB`, `-Scoped-VAE`, `-VMM`, `-Dual-Path`, `-Pacer`, `-NUMA`) | **26** |
| **G8** | §6.6 Fig. 9(a) (`InternVL-U` 40 GB + 12 GiB) | 40 GB `q=1.60` (`Crossfade`, `-Dual-Path`, `Prism`, `TetriServe`, `Mono-DP`, `Static-Fission`) + 12 GiB `q=0.50, 1.20` (`Crossfade`, `Prism`, `TetriServe`, `Mono-DP`, `Static-Fission`, `Naive-Offload`, `Graceful-Adm`) | **15** |
| **G9** | §6.6 Fig. 9(b) (`2×8` Ethernet `q=1.60`) | 5 policies (`Crossfade`, `Prism`, `TetriServe`, `Static-Fis.+Swap`, `Mono-KVSwap`) on 16 A100s | **5** |

### 3.4 Wave 2 — Sensitivity & Parity Supplements (After Wave 1 Acceptance, ~37 runs)

| Group | Paper Target | Scope & Policies | Est. Runs |
| --- | --- | --- | --- |
| **G3** | §6.2 Table 2 (`slo_scale`, `bursty_cv`, `40 GB b=2 VAE`) | `slo_scale` 3 extra `(k_ar, k_dit)` × 3 (`Crossfade`, `Prism`, `TetriServe`); `bursty_cv` `CV in {2, 4, 6}` × 3; native 40 GB `b=2` VAE (`Crossfade`, `-VMM`, `Prism`, `TetriServe`, `Mono-KVSwap`) | **23** |
| **G4-Think** | §6.3 Think-Time (`q=0.60`, `0/5/15/30 s`) | `Crossfade(swap)`, `Crossfade(recomp)`, `Prism`, `Mono-KVSwap` | **12–16** |
| **G6** | §6.5 Table 4 (`exactness` 165-sess) | `Crossfade v2` vs. vanilla `Mono-DP` (`generate_text`) bit-exactness parity | **2** |

---

## 4. Infrastructure Guardrails

- **No Container Image Builds**: All native extensions (`libcrossfade_*.so`, `kvcached.vmm_ops`) compile inside the existing Kairos container `/tmp` during Wave 0 staging.
- **Storage Guard (`/data`)**: Check `df -h /data` before every upload/submission; pause and notify user above `80%` (hard stop at `> 850 GiB` or `>= 85%`). Store compact JSON reports + provenance only (no bulk PNG dumps to `/shared/output/`).
