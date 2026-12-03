# MorphServe Curated Experimental Results (`results/`)

This directory retains only **reusable hardware characterization profiles**, **canonical OSDI '27 Wave-2 (`3cd8760`) results**, and **non-superseded A100 experimental artifacts / reviewer probes**. Expired v1 runs, failed gates, duplicates, and raw `*.log` files are excluded.

## Directory Layout

### 1. `hardware-profile/` — Reusable 8×A100-PCIE-40GB Hardware & Fabric Profiles (Tracked)

| Directory | Build Commit | Primary Report | Summary |
| --- | --- | --- | --- |
| `hardware-profile/vmm-microbench/` | `df6a266` | `vmm-bench.json` | CUDA VMM granularity sweep (`64 MiB` super-handles), solo H2D bandwidth, zero residual memory leak |
| `hardware-profile/topo-8gpu/` | `df6a266` | `topo-8gpu-report.json` | 8×A100 PCIe/NUMA topology, dual-half H2D contention (`socket0`/`socket1`), NCCL P2P pair bandwidth matrix |
| `hardware-profile/motivation-baseline/` | `3d0f60c` | `motivation-report.json` | Monolithic single-GPU VAE/KV OOM stress (`512` / `1024`) and two-stage SHM KV transfer baseline |
| `hardware-profile/module2-pcie-numa/` | `16c21dd` | `module2-report.json` | Shared NUMA `memfd` mirror, half-node H2D pacer (`paced` vs `unpaced`), BAGEL dual-path crossover |
| `hardware-profile/multinode-2x8-net/` | `403e7aa` | `m25-multinode-2x8-report.json` | 2×8-GPU inter-node NCCL/TCP fabric probe (`intra_half_pcie`, `intra_node_cross_socket`, `inter_node_fabric`) |
| `hardware-profile/mot-concurrency/` | `3cd8760` | `mot-concurrency-hbm.json` | Live 1×A100-40GB multi-session `BAGEL-7B-MoT` concurrency HBM wall (`C=1..24`, No-CoW vs LECP CoW + `$1024^2$` b=2 FLUX VAE spike, 40GB/80GB crossing points) |

### 2. `osdi27-wave2-3cd8760/` — Latest Canonical OSDI '27 Wave-2 Campaign (8×A100-40GB, Commit `3cd8760`)

| Subdirectory | Primary Artifacts | Summary |
| --- | --- | --- |
| `suite_a/` | `per_policy/*.json` (6 policies) | Full 8×A100 40 GB QPS sweep (`0.15..1.10` RPS; MorphServe 0 OOM across all QPS) |
| `suite_b_q080/` | `m23-suite-b-report.json` | 360 s phase-shift (`q=0.80`, 7 policies), 15-point `skew_sweep`, 165-session `lossless_parity` (`SSIM=1.0`, AR 100% exact), `two_tier_accuracy` |
| `ablations_q040/` | `ablations_q0p4.json` | Merged 10-variant LOO ablation at `q=0.40` (incl. `no_work_stealing`, `naive_host_offload`) |
| `ablations_q110/` | `per_ablation/*.json` (11 variants) | High-load 11-variant LOO ablation at `q=1.10` |
| `seed_variance/` | `m23-3seed-variance-report.json` | Multi-seed variance (`seeds=2027, 2028` paired with `suite_a` seed `2026`) for `morphserve` & `prism_tetriserve_coloc` |
| `vllm_omni/` | `vllm_omni_q0p{15..80}.json` | Standalone upstream `vllm-omni 0.30.0` 8×A100 sweep (`q=0.15..0.80`) |
| `microbench/module2/` | `module2-report.json` | 8×A100 Module 2 dual-path/NUMA/pacer verification (`status: ok`) |
| `_runners/` | Active Wave-2 `.sh` / `.py` launchers | Launch scripts for pending Wave-2 jobs (`w24`–`w26`) |

### 3. `osdi27-v2/` — Non-Superseded Stage-1 Gate & Earlier v2 Suites

| Directory | Tracked | Primary Reports | Purpose (Retained Until Wave-2 Replacement) |
| --- | --- | --- | --- |
| `osdi27-v2/stage1-gate/` | Yes | `stage1-gate-summary.json`, `module{1,3,4}/`, `vmm-bench.json`, `sim_subablations.json`, `bagel_1gpu/`, `internvlu_1gpu/` | 1×A100 Stage-1 gate & calibration reference cited in `topology.hpp` / `performance_atlas.cpp` |
| `osdi27-v2/r2e-lowqps/` | Yes | `m23-lowqps-slo-report.json` | Ultra-low QPS sweep (`0.05, 0.10, 0.15, 0.25, 0.30` RPS) |
| `osdi27-v2/r2c-internvlu/` | Yes | `m24-internvlu-report.json` | Tracked `b0a2b02` InternVL-U Regime A (40 GB) + Regime B (12 GiB) baseline |
| `osdi27-v2/r2f-thinktime/` | No | `m23-think-time-report.json` | 8×A100 think-time sweep (`0, 5, 15, 30 s` @ `q=0.6`) |
| `osdi27-v2/r3-multinode-2x8/` | No | `m25-multinode-2x8-e2e-report.json`, `m25-multinode-2x8-report.json` | 2×8 (16-GPU) multi-node E2E run including `morphserve` |

### 4. Unique Pre-Wave-2 A100 Supplements & Reviewer Probes

Retained in-place for experiments whose Wave-2 (`w24`–`w26`) replacements have not yet landed or whose probe outputs are final:

- `osdi27-r1-a0895d7/`: `internvl-u-12g/` (best complete 8×A100 InternVL-U run), `think-recompute-30s/` (0-error `morphserve_kv_recompute`), `bagel-quota-probe-34g/`, and `vllm-omni-8g/{vanilla_vllm_omni_qps1_10.json,vanilla_vllm_omni_phase_shift_360s.json}` (only v2-window vLLM-Omni `q=1.10` & `phase_shift_360s`).
- `osdi27-r1-b856dca-baselines/`: `quota35g/m23-suite-a-report.json` (35 GiB BAGEL baseline sweep) and `multinode-2x8/*.json` (4-baseline 2×8 E2E).
- `osdi27-r2-b2da746-gate2/`: `quota35g/*/m23-suite-a-report.json` (0-OOM MorphServe 35 GiB quota) and `ab_40gb/{arena2_vae_on,no_spec_loopback}/` (40 GB design-decision ablations).
- `osdi27-r2-7f4dfb7/`: `internvlu_fair_12g/m24-internvlu-report.json` (fair `graceful_admission_coloc` & 0-OOM `naive_host_offload` Regime-B baselines) and `vllm_omni_capability_audit.txt`.
- `osdi27-r2-e7ac028/`: `morphserve_12g_report.json` (post-fix 0-OOM InternVL-U 12 GiB MorphServe verification).
- `osdi27-r2-3cd8760/`: `branch3_m4_cudagraph_sensitivity.json` (CUDA Graph vs eager sensitivity), `mmvet_16q/module4-report.json` (independent chat MM-Vet judge + 100% B=1..4 batch-invariant verification), and `pytest.txt` (218 passed).
- `osdi27-r2-c8fc739-probes/`: `branch2_green_ctx_pareto.json` (live Green Context SM-split Pareto sweep) and `branch5_mmvet_218/module4-report.json` (full 218-item MM-Vet baseline until Wave-2 `w26_m4_full_1g` lands).
- `osdi27-r2-e1708d7-gate1/`: `innov1-probe-report.json` (B=1..8 28-layer Triton vs cuBLAS bit-exactness probe).
- `osdi27-r2-innov2-probe/`: `innov2-probe-report.json` (Green Context VMM safety & piggyback MoT prefill feasibility probe).

## Hygiene Policy

- Do **not** store `*.log`, `*.nsys-rep`, `*.sqlite`, raw checkpoint dumps, or duplicated `vllm_omni_ref/` trees under `results/` (`deploy/kairos/scripts/build_stage.sh` strips them during build staging).
- Preserve `BUILD_INFO.json`, `runtime-facts*.json`, and `memory-summary*.json` provenance alongside retained reports.
