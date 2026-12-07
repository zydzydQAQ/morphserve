# MorphServe Experiment Consolidation Plan (Tier-1 Pragmatic Reuse)

This document specifies the consolidated experiment plan for MorphServe (`Crossfade` in paper notation) on `jjjkairos` (`8×A100-PCIE-40GB` nodes). The top-level **OSDI '27 Revision Addendum** below records the **7 locked revision decisions** and supersedes earlier Tier-1 pragmatic reuse assumptions wherever noted; Sections 1–5 preserve the underlying global invariants, canonical 6-category result layout, baseline Tier-1 matrix, Fixes 1–4 summary, and Kairos staging/execution workflow.

---

## OSDI '27 Revision Addendum (Locked 7 Decisions)

The following 7 decisions are **locked** for the OSDI '27 revision pass and govern code, experiments, documentation, and manuscript alignment:

1. **Decision 1 — Route A Core 5-Policy Matrix (CoW & Loopback in Ablations)**:
   - Core end-to-end comparison sweeps evaluate exactly **5 policies**: `Crossfade` (`morphserve`), `Prism-WT` (`prism_tetriserve_whole_turn`), `Mono-KVSwap` (`monolithic_kv_swap`), `Static-Fis.+Swap` (`static_nccl_fission_kvswap`, plus `2U:6G` / `6U:2G` splits in phase-shift), and `vLLM-Omni`.
   - `CoW` CFG prefix sharing and `GPU Loopback` are evaluated and quantified explicitly in the `ablation_study/` matrix (`-CoW`, `-Loopback`, `-CoW/Loop.`) rather than as separate headline comparison baselines (`Prism+CoW` remains pruned from main sweeps).

2. **Decision 2 — Promotion of `GpuWaitQueueScheduler` (`memory_slack`) into §4.2 + Symmetric Verification**:
   - `GpuWaitQueueScheduler` (`memory_slack`: 3-bucket causal Moore-Hodgson EDF/SRPT with deadline-safe memory-fit bypass, `bypass_kills_shorter_feasible` guard, and `45 s` / `5`-bypass anti-starvation aging) is formally promoted into **§4.2** (`04-design.tex`) as a core C1 mechanism.
   - All baseline policies faithfully execute standard `FCFS` per-GPU queueing.
   - Queue-scheduling impact is isolated explicitly via `-Queue` (`no_queue_sched`) in `ablation_study/`, supplemented by a symmetric **`Prism-WT + Queue`** (`prism_tetriserve_whole_turn` with `gpu_queue_mode="memory_slack"`) verification check at key `rate_scale` operating points and across `bursty_cv` to decouple sub-step preemption from queue reordering.

3. **Decision 3 — Equalized 40 GB Elastic KV Floor (`2,816 MiB`), 40 GB `TriPool-VMM` Overflow Thrashing Fix & Honest C1-vs.-C2 Scoping**:
   - Equalize `Prism-WT`'s 40 GB elastic KV headroom floor (`kv_vmm_only=True`) to the exact same **`2,816 MiB`** non-VAE PyTorch floor used by `Crossfade` (`python/morphserve/models/bagel_adapter.py:L1102-L1119`), eliminating asymmetric HBM headroom.
   - Fix 40 GB `TriPool-VMM` overflow allocation/reclaim thrashing under sustained load.
   - Scope paper claims honestly across operating regimes: **40 GB `b=1`** gains are **C1-led** (sub-step preemption, coalescing, and causal queue scheduling, supported by CoW/routing), while **C2-led** gains (`TriPool-VMM` dual-tier super-handles, headroom-gated Scoped-VAE Arena-2, and Drop-Clean expert morphing) govern **constrained HBM quotas (`35 GiB` `BAGEL`, `12 GiB` `InternVL-U`)** and **native 40 GB batch-2 (`b=2`) VAE**.

4. **Decision 4 — 1×A100 CUDA Graph + Per-CFG-Branch (`~13.3 ms`) Preemption Prototype**:
   - Build and measure a standalone `1×A100` CUDA Graph + **per-CFG-branch** (`~13.3 ms` per branch vs. `~40 ms` full 3-branch MoT layer) preemption prototype closing the $1024^2$ CUDA-Graph temporal chasm where full-layer yields exceed the $2\times$ CG TPOT budget ($D_{\text{ar}} = 28.62\text{ ms}$).

5. **Decision 5 — Prune Eq. 4 (`04-design.tex`) to Match Live Executed Code**:
   - Remove un-wired dynamic flow counts ($n_{\text{conc}}$ and un-paced $n_{\text{h2d}}$) and the zero-impact $H=64$ round-trip multiplier ($\gamma = 1 + \hat{p}_{\text{edit}}$, which evaluates to $\gamma \equiv 1.0$ on unified `dual_path` peers) from Eq. 4 and its surrounding §4.3 prose.
   - Express Eq. 4 strictly in terms of what the live C++17 `DualPathMorphRouter` executes: empirically calibrated fabric-tier bandwidth $R_{\text{p2p}}(\tau)$ ($\tau \in \{\text{intra}, \text{xsock}, \text{xnode}\}$), handoff latency $T_{\text{ho}}(\tau)$, per-root PCIe pacer wait $W_{\text{h2d}}(g)$, two-stage pipeline stall $T_{\text{dma}}(g)$ (Eq. 3), queue wait $Q_g$, and the 3 safety guards.

6. **Decision 6 — Decisive C2 Proof Pack (35 GiB OOM Fix, Same-Node `64+2 vs. Uniform 2 MiB`, Native 40 GB `b=2` VAE)**:
   - Eliminate the residual `0/1` non-steady OOM at `35 GiB, q=0.40` to achieve clean `0/0` steady and non-steady OOMs across the entire 35 GiB sweep.
   - Run a same-node paired 35 GiB comparison of dual-tier **`64+2 MiB` vs. uniform `2 MiB`** VMM to demonstrate end-to-end super-handle necessity under memory pressure.
   - Run a **native 40 GB `b=2` (batch-2 VAE)** cluster experiment demonstrating Arena-2 Scoped-VAE necessity on full 40 GB GPUs without artificial quotas.

7. **Decision 7 — Un-Smoothed True Bursty `BurstGPT + GenTD26` Trace Across Full `rate_scale` + Online `slo_scale` & `bursty_cv`**:
   - Remove the 30 s forced uniform block pacing from `dual_trace` (`BurstGPT + GenTD26`) so real-trace arrival bursts are preserved faithfully; rerun the full `rate_scale` matrix across **all 5 core policies including `vLLM-Omni`** (superseding earlier Tier-1 reuse of block-paced baseline runs).
   - Annotate every offered rate $q$ with explicit saturation capacity $R_0$, normalized utilization $\rho = q / R_0$, and empirical **`steady_arrival_cv`** (alongside `actual_arrival_cv`).
   - Pair with online live **`slo_scale`** sweeps and independent synthetic `Gamma(CV)` **`bursty_cv`** sweeps (including the symmetric `Prism-WT + Queue` verification from Decision 2).

---

## 1. Setup Invariants & Evaluation Protocol

All consolidated experiments obey the following invariants:

1. **Global Preemption Guard Policy (`Guard (5) = OFF`)**:
   - `enable_dit_slo_preempt_guard = false` is the global default across `PolicyConfig` (C++), `EnginePolicyConfig` (Python), and all primary presets (`morphserve`, `prism_tetriserve_whole_turn`, `prism_tetriserve_coloc`, and all ablation presets).
   - Explicit opt-in remains supported via the `prism_tetriserve_wt_guard` preset or explicit override `enable_dit_slo_preempt_guard=true` for guard-sensitivity studies.
2. **Core Evaluated Systems (5 Policies — Route A)**:
   - `Crossfade` (`morphserve`): Full 4-module MorphServe system (`TriPool-VMM` with headroom-gated Scoped-VAE, `Dual-Path Routing + Pacer/NUMA`, `LECP CoW + GPU Loopback`, `Layer-Chunk EDF Preemption` + `GpuWaitQueueScheduler` [`memory_slack`], `Guard (5) = OFF`).
   - `Prism-WT` (`prism_tetriserve_whole_turn`): Whole-turn step-preemptive colocation with KV-only VMM (equalized `2,816 MiB` 40 GB elastic floor per Decision 3), idle KV swap, and `FCFS` queueing (`Guard (5) = OFF`); additionally verified with symmetric `Prism-WT + Queue` (`memory_slack`) at key `rate_scale` points and `bursty_cv` per Decision 2.
   - `Mono-KVSwap` (`monolithic_kv_swap`): Monolithic data-parallel serving with idle KV host swapping and `FCFS` queueing.
   - `Static-Fis.+Swap` (`static_nccl_fission_kvswap`, 4-Und / 4-Gen split; plus `static_2u6g_kvswap` and `static_6u2g_kvswap` in phase-shift): Static disaggregation over NCCL with idle KV host swapping and `FCFS` queueing.
   - `vLLM-Omni`: External baseline evaluated via `run_vllm_omni_baseline_8gpu.py`.
   - *Ablation-only / dropped*: `CoW` and `GPU Loopback` are isolated in `ablation_study/`; `Prism+CoW` (`prism_tetriserve_cow`) is pruned from core sweeps.
3. **Metrics Hierarchy**:
   - **Primary Metric**: Steady-state **Turn-Level Joint SLO Attainment (%)** (`steady_turn_slo_attainment_pct`) and **Turn-Level Joint SLO Goodput** (`steady_turn_slo_goodput_rps` / `steady_turn_goodput_tps`), evaluated under joint per-turn constraints: modality-normalized AR TTFT, `turn_p95` AR TPOT, resolution-normalized DiT turn latency, Active-JCT, and **0-OOM** (`steady_oom_sessions == 0`).
   - **Secondary Metric (reported alongside)**: Steady-state **Session-Level Joint SLO Attainment (%)** (`joint_slo_attainment_pct`) and Session Goodput (`joint_slo_goodput_rps`), plus P50/P95/P99 latency tails (`ar_ttft_*`, `ar_tpot_*`, `dit_turn_*`, `active_jct_*`), peak NVML memory (`peak_nvml_used_mib`), KV swap counters, and Path A/B counts.
4. **Theoretical Saturation Capacities (8×A100-40GB)**:
   - **`BAGEL-7B-MoT` (`tight_mot`)**: Mean active GPU demand `25.86 GPU-s / session` $\implies$ theoretical 8-GPU saturation capacity $R_0 = 8 / 25.86 = \mathbf{0.309\text{ RPS}}$. Every offered rate $q$ is annotated with normalized utilization $\rho = q / R_0$.
   - **`InternVL-U` (`bridge_mllm_dit`)**: Mean active GPU demand `15.13 GPU-s / session` $\implies$ theoretical 8-GPU saturation capacity $R_0 = 8 / 15.13 = \mathbf{0.529\text{ RPS}}$ ($\rho = q / R_0$).
5. **Dual-Model Eager E2E Symmetry Disclosure**:
   - All E2E multi-GPU serving experiments for both `BAGEL-7B-MoT` and `InternVL-U` execute symmetrically in eager PyTorch mode across all compared systems. CUDA Graph sensitivity is reported separately in microbenchmark `probe_m4_cudagraph_sensitivity.py` rather than asymmetrically enabled on one baseline.
6. **Same-Build + Same-Node Pairing**:
   - Directly compared systems (in particular `Crossfade` vs. `Prism-WT`, and leave-one-out ablations vs. `Full`) MUST execute from the exact same immutable `KAIROS_BUILD=<sha>` and be paired on the same physical 8-GPU node (within a single batched job or matched node placement) to eliminate cross-node clock and PCIe variance.
7. **Remote Storage Gate**:
   - Before every rsync, staging upload, or job submission on `jjjkairos`, verify `df -h /data`. Do not launch new work if `/data` utilization exceeds **80%** (hard stop at **85%** / **850 GiB** per workspace policy).

---

## 2. Canonical 6-Category Results Directory Mapping

All consolidated artifacts map cleanly into 6 top-level categories under the consolidated results root:

| Category | Scope & Contents |
| --- | --- |
| `motivation/` | Motivation characterization: HBM footprint & transient VAE spikes, AR-vs.-DiT interference, CFG KV prefix redundancy, static-split mismatch under phase shift, and preemption granularity trade-offs. |
| `rate_scale/` | Offered-rate scaling sweeps (`40 GB` full HBM and `35 GiB` constrained HBM) annotated with both offered QPS $q$ and normalized utilization $\rho = q / R_0$. |
| `slo_scale/` | Online live SLO-tightness sensitivity sweeps at `40 GB, q=0.40` across synchronized `(k_ar, k_dit)` SLO multipliers. |
| `bursty_cv/` | Controlled synthetic `Gamma(CV)` arrival burstiness sweeps (`q=0.25`, `40 GB`) with empirical `actual_arrival_cv` and `steady_arrival_cv` telemetry. |
| `ablation_study/` | Same-node leave-one-out (`LOO`) module & mechanism ablations under `Guard (5) = OFF` at `40 GB (q=0.40)` and `35 GiB (q=0.80)`. |
| `other/` | Online 360s Modality Phase-Shift (`q=0.80`), `2×8` 16-GPU Multi-Node Scaling (`Wave G3`, `Guard=OFF`), `InternVL-U` (`bridge_mllm_dit`) validation, Think-Time KV-residency sweep, Module 1–4 microbenchmarks, and Two-Tier Exactness/Accuracy parity. |

---

## 3. Baseline Tier-1 Matrix (Historical Reference — Superseded on `dual_trace`, C2 Proof & CG Prototype by Addendum Decisions 2–7)

> **Revision Note**: Under **Addendum Decisions 2–7** above, un-smoothed `dual_trace` reruns cover **all 5 core policies including `vLLM-Omni`** across `rate_scale`, plus symmetric `Prism-WT + Queue` checks, the 35 GiB `64+2 vs. uniform 2 MiB` paired run, native 40 GB `b=2` VAE cluster run, and the `1×A100` CUDA Graph per-CFG-branch (`~13.3 ms`) prototype. The table below retains the original Tier-1 pragmatic reuse structure for reference.

### 3.1 Summary Table

| Category | Sub-Experiment | Operating Points | Reused Policies (0 runs) | Rerun Policies (Post Fixes 1–4) | Est. Runs |
| --- | --- | --- | --- | --- | --- |
| `rate_scale/` | 40 GB Full HBM (8×A100) | $q \in \{0.15, 0.20, 0.25, 0.40, 0.80, 1.10\}$ ($\rho \in \{0.49, 0.65, 0.81, 1.29, 2.59, 3.56\}$) | `vLLM-Omni`, `Mono-KVSwap`, `Static-Fis.+Swap` | `Crossfade` + `Prism-WT` (same-node paired) | **12** |
| `rate_scale/` | 35 GiB Constrained Quota | $q \in \{0.20, 0.40, 0.80, 1.10\}$ ($\rho \in \{0.65, 1.29, 2.59, 3.56\}$) | Clean `q=0.80` DNF/OOM baselines (2–4 runs reused) | 4 internal core policies (`Crossfade`, `Prism-WT`, `Mono-KVSwap`, `Static-Fis.+Swap`) | **12–14** |
| `slo_scale/` | 40 GB Live SLO Scale (`q=0.40`, $\rho=1.29$) | `(k_ar, k_dit)` $\in \{(1.8, 2.0), (2.0, 2.5), (2.0, 3.0)^\dagger, (2.5, 3.5), (3.0, 4.0)\}$ | `(2.0, 3.0)` reused from `rate_scale` 40 GB `q=0.40` | 4 new `(k_ar, k_dit)` points $\times$ 4 internal core policies (+ optional `vLLM-Omni` check) | **16** |
| `bursty_cv/` | 40 GB Synthetic `Gamma(CV)` (`q=0.25`, $\rho=0.81$) | $\text{CV} \in \{1.0, 2.0, 4.0, 6.0\}$ (same-seed paired; longer window or 2–3 seeds at CV 4.0/6.0) | None (new independent Gamma generator) | 4 CVs $\times$ 4 internal core policies (+ optional 35 GiB $\text{CV}\in\{1,2,4\}$) | **16+** |
| `ablation_study/` | 40 GB LOO (`q=0.40`, `Guard=OFF`) | Single point `q=0.40`, 1 seed, same-node | Unaffected Wave E LOO runs | Add `-Queue` (`no_queue_sched`); rerun affected `Full` / `-Dual-Path` as needed | **1–3** |
| `ablation_study/` | 35 GiB LOO (`q=0.80`, `Guard=OFF`) | Single point `q=0.80`, 1 seed, same-node | `Full` reused from 35 GiB `rate_scale` `q=0.80` | `-VMM`, `-Scoped-VAE`, `-Dual-Path`, `-Pacer`, `-NUMA` under `Guard=OFF` | **5** |
| `other/` | 360s Phase-Shift (`q=0.80`) | Continuous 3-phase shift (`120s × 3`) | Static-split & monolithic baselines | `Crossfade` + `Prism-WT` (same-node paired) | **2** |
| `other/` | `2×8` 16-GPU Multi-Node | Existing verified Wave G3 (`Guard=OFF`) | All (switch directly to Wave G3) | None | **0** |
| `other/` | `InternVL-U`, Think-Time, Microbenchmarks, Exactness | Existing verified runs | All reused as-is | None | **0** |
| **Total (Tier-1 Core)** | — | — | — | — | **~64 (58–65)** |

> $^\dagger$ `(k_ar, k_dit) = (2.0, 3.0)` at `40 GB, q=0.40` is identical to the canonical `rate_scale` 40 GB `q=0.40` point and is reused directly without duplication.

### 3.2 Experiment-Specific Protocol Details

- **`rate_scale` (40 GB)**: Preserve the 6-point grid `(0.15, 0.20, 0.25, 0.40, 0.80, 1.10)` with dual x-axis annotations ($q$ in RPS and $\rho = q / 0.309$). Run `Crossfade` and `Prism-WT` back-to-back on the same node after Fixes 1–4.
- **`rate_scale` (35 GiB)**: Align all 4 internal core policies onto the exact 4-point grid `(0.20, 0.40, 0.80, 1.10)` using `WorkerBudgetPlanner.compute_bagel_quota_overrides(..., constrained_gib=35.0)`. Clean `q=0.80` DNF/OOM baseline runs are reused where quota verification is identical.
- **`slo_scale` (40 GB, `q=0.40`)**: Must execute **online live runs** (not offline post-hoc threshold re-scoring), because `--slo-scale-k` and `--dit-slo-scale-k` actively change runtime EDF chunk sizing (`tpot_slo_ms`), preemption deferral budgets, and router slack estimates.
- **`bursty_cv` (40 GB, `q=0.25`)**: Uses `--arrival-pattern gamma --arrival-cv <CV> --arrival-seed <SEED>`, bypassing both 30 s block forcing and winsorizing so empirical inter-arrival CV matches target CV cleanly. Every run logs both `actual_arrival_cv` (full trace) and `steady_arrival_cv` (steady-state window). For heavy-tailed `CV in {4.0, 6.0}`, either extend the steady window (e.g., `--arrival-duration-s 480 --steady-s 390`) or average across 2–3 paired seeds (`2026, 2027, 2028`) to bound finite-sample arrival variance.
- **`ablation_study`**: Run 1 seed per variant on the same node under `Guard (5) = OFF`. At `35 GiB, q=0.80`, run all 5 memory/routing/transport ablations (`no_m1_tripool_vmm`, `no_m1_scoped_vae`, `no_m2_dual_path`, `no_pacer_only`, `no_numa_only`) paired against `Full` under identical `Guard (5) = OFF` semantics.

---

## 4. Summary of Code Changes (Fixes 1–4)

| Fix | Scope & Files | Summary |
| --- | --- | --- |
| **Fix 1 — Guard (3) Layer-Aware Slack** | `python/morphserve/worker/preemptive_scheduler.py`, `tests/python/test_guard3_layer_slack.py` | Include active DiT `ema_layer_ms` in `PreemptionSession._poll_external`'s `tight_thresh_ms = ema_ar_ms + ema_lay_ms + guard_ms + 12.0` (removing the `0.90 * tpot_slo_ms` clamp that let mid-layer light prefills during `~40 ms/L` `1024^2` DiT push active AR decode past `101.4 ms`). Zero `ema_lay_ms` during `drain()`, add a bounded post-decode light-AR starvation escape (`_light_cap_ms` gated on `post_decode_slack`), and trigger the bounded 1× recheck in `_service_due_with_recheck` when post-step admission leaves insufficient slack for the next DiT layer. |
| **Fix 2 — Resolution-Aware AR Routing** | `router.{hpp,cpp}`, `c_api.cpp`, `cost_router.py`, `cluster_engine.py` | Incorporate active DiT resolution / per-layer latency pressure into AR placement & reservation scoring so incoming AR turns prefer idle or `512^2` GPUs over `1024^2`-saturated GPUs. |
| **Fix 3 — Global Default `Guard (5) = OFF`** | `include/morphserve/control/policy.hpp`, `src/morphserve/control/policy.cpp`, `python/morphserve/engine/config.py` | Flip default `enable_dit_slo_preempt_guard` from `true` to `false` in C++ `PolicyConfig`, Python `EnginePolicyConfig`, and all primary presets (`morphserve`, `prism_tetriserve_coloc`, `prism_tetriserve_whole_turn`, `prism_tetriserve_cow`, ablations), while keeping `prism_tetriserve_wt_guard` and explicit override `enable_dit_slo_preempt_guard=true` intact. |
| **Fix 4 — Independent Synthetic `Gamma(CV)` Arrivals, Un-Smoothed `dual_trace` & CV Telemetry** | `python/morphserve/engine/workload.py`, `python/morphserve/bench/run_phase2_bagel_main.py`, `src/morphserve/control/report_aggregator.cpp`, `tests/python/test_bursty_cv_workload.py` | Add `generate_gamma_arrivals` ($\alpha = 1/\text{CV}^2, \beta = \text{CV}^2/q$, no 30 s block forcing, no winsorizing, CV-invariant single-constant span scaling) and `compute_arrival_cv`; extend `build_time_window_suite` with `arrival_pattern`, `arrival_cv`, `arrival_seed`; per **Addendum Decision 7**, remove forced 30 s uniform block pacing from `dual_trace` (`BurstGPT + GenTD26`) so real burstiness is preserved across full `rate_scale`; expose `--arrival-pattern`, `--arrival-cv`, `--arrival-seed`, `--slo-scale-k`, `--dit-slo-scale-k` in `run_phase2_bagel_main.py`; emit `actual_arrival_cv` and `steady_arrival_cv` in `ReportAggregator`. |

---

## 5. Kairos Staging, Verification & Batched Execution Procedure

All C++/CUDA compilation, native `ctest`, full `pytest`, and multi-GPU runs execute exclusively inside existing container images on `jjjkairos` (never local WSL compilation, never container image builds).

### Step 0 — Preflight Gate
1. Verify remote `/data` usage via `ssh jjjkairos 'df -h /data'` (must be **< 80%**).
2. Verify active jobs (`/api/jobs`) and free GPU capacity via `kairos-toolkit/tools/kairos_resources.py` to avoid duplicate job names or quota exhaustion.

### Step 1 — Commit & Stage Source (Write-Once)
Commit Fixes 1–4 cleanly in `/mnt/e/000_code/zyd-2026/morphserve`, then stage source-only (no local build):
```bash
bash /mnt/e/000_code/zyd-2026/kairos-toolkit/tools/deploy_build.sh \
  --project morphserve \
  --repo /mnt/e/000_code/zyd-2026/morphserve \
  --mode stage <SHA>
```
This stages immutable source to `/data/share/jjjkairos/code/morphserve/.src-<SHA>/`.

### Step 2 — `1×1 GPU` Stage-1 Compile + CTest + Pytest Gate
Submit a short `1×1 GPU` Kairos job (`KAIROS_BUILD=<SHA>`) running `deploy/kairos/scripts/16_osdi27_stage1_1gpu_gate.sh`:
1. Compiles `libmorphserve_core.so` and all 4 C++ test binaries in container `/tmp`.
2. Runs full `ctest` (`test_tripool_vmm`, `test_runtime_transport`, `test_control_engine`, `test_c_api`).
3. Runs full `pytest` across `tests/python/` including new `test_guard3_layer_slack.py` and `test_bursty_cv_workload.py`.
4. Atomically publishes immutable `/shared/code/morphserve/builds/<SHA>/` with `BUILD_INFO.json`.

### Step 3 — `1×8 GPU` Batched Execution Waves
After Step 2 passes cleanly, launch `1×8 GPU` jobs pinning `KAIROS_BUILD=<SHA>` (verifying `BUILD_INFO.json` at startup) in paired waves:
- **Wave 1 (`rate_scale` 40 GB + `other` Phase-Shift)**: Same-node paired `Crossfade` + `Prism-WT` across `q in {0.15, 0.20, 0.25, 0.40, 0.80, 1.10}` (12 runs) + Phase-Shift `q=0.80` (2 runs).
- **Wave 2 (`rate_scale` 35 GiB + `ablation_study` 35 GiB & 40 GB)**: `q in {0.20, 0.40, 0.80, 1.10}` across 4 core policies (12–14 runs) + 35 GiB `q=0.80` 5-variant LOO + 40 GB `q=0.40` LOO delta (6–8 runs).
- **Wave 3 (`slo_scale` 40 GB `q=0.40`)**: 4 live `(k_ar, k_dit)` pairs $\times$ 4 core policies (16 runs).
- **Wave 4 (`bursty_cv` 40 GB `q=0.25`)**: Synthetic `Gamma(CV)` across `CV in {1.0, 2.0, 4.0, 6.0}` $\times$ 4 core policies, same seed paired (16+ runs).

Monitor every submitted job actively until completion, check `df -h /data` between waves, verify `error_sessions == 0`, `nvml_max_stray_pid_count == 0`, and empirical `actual_arrival_cv` / `steady_arrival_cv` before consolidating artifacts into the 6 canonical directories.
