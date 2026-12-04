# MorphServe / Crossfade Experimental Results Ledger (`results/`)

This directory organizes all live **A100-PCIE-40GB** ($1{\times}1$, $1{\times}8$, $2{\times}8$) experimental artifacts by **experimental nature** (7 functional categories + `_archive/`) rather than commit hash or submission batch. Each report JSON resides in **one canonical path** (zero duplicate copies), with cross-cutting metrics indexed below.

---

## 1. Directory Map (7 Functional Categories + Archive)

| Category Directory | Scope & Experimental Nature | Primary Paper Sections |
| --- | --- | --- |
| [`01_motivation_and_hardware/`](./01_motivation_and_hardware/) | Hardware topology/fabric profiles and OSDI Motivation profiling across Space (HBM/VMM), Topology (multi-tier fabric), and Time (granularity chasm, Green Context, CUDA Graph, anti-phase ping-pong) | §3.1–§3.3, Fig. 3, Table 1 |
| [`02_subsystem_microbenchmarks/`](./02_subsystem_microbenchmarks/) | Pillar 1–3 isolated microbenchmarks (Modules 1–3, lazy mirror, VMM+CUDA Graph overhead), Stage-1 1-GPU calibration, unit/regression gates (`ctest`/`pytest`), and exploratory probes | §4, §6.4, Table 2 |
| [`03_e2e_bagel_40gb/`](./03_e2e_bagel_40gb/) | Main $8{\times}$A100 `BAGEL-7B-MoT` 40 GB QPS sweep (`0.15..1.10` RPS), upstream `vLLM-Omni 0.30.0`, 3-seed variance, and Round-1 strong baselines (`prism_tetriserve_whole_turn`, `prism_tetriserve_cow`, `SF+KVSwap` low-QPS, `q=0.225`) | §6.2, Fig. 6 |
| [`04_dynamic_workloads_and_sensitivity/`](./04_dynamic_workloads_and_sensitivity/) | Continuous 360 s Phase-Shift (`q=0.80`, `0.40`, `0.30`), 15-point `skew_sweep`, think-time sweep (`0..30 s`), and low-QPS sensitivity | §3.2 (skew), §6.3, Fig. 7 |
| [`05_ablations/`](./05_ablations/) | Leave-one-out ablations on 40 GB (`q=0.40` single-seed & 3-seed split `-CoW`/`-Loopback`/`-Coalesce`, `q=1.10`), 35 GiB (`-VMM`, `-Scoped-VAE`), and 40 GB design-decision probes | §6.4, §6.6, Fig. 8, Fig. 9(c) |
| [`06_generality_quotas_and_multinode/`](./06_generality_quotas_and_multinode/) | Cross-architecture `InternVL-U` (40 GB + 12 GiB), `BAGEL-7B-MoT` 35 GiB hard quota (Wave-2 + Round-1 fixed eviction sizing), and live $2{\times}8$ (16-GPU) Ethernet scaling | §6.6, Fig. 9 |
| [`07_exactness_and_quality/`](./07_exactness_and_quality/) | Full 218-item MM-Vet (cuBLAS vs. BI-Triton), active-morphing post-eviction bit-exactness, and index to live 165-session parity | §6.5, Table 3 |
| [`_archive/`](./_archive/) | Superseded pre-Wave-2 / earlier Round-1 snapshots and historical launcher scripts retained strictly for provenance (not read by figure scripts) | Provenance only |

---

## 2. OSDI '27 Motivation Blueprint & Supplement Plan

### 2.1 Narrative Scope (Layered Generalization, Closed on $8{\times}$A100)

Motivation (§3) separates **cross-generation structural bottlenecks** (invariant across 40 GB PCIe A100 and 80 GB+ NVLink/RDMA A800/H100) from the **capacity-oversubscribed / PCIe fallback regime**:

- **Cross-Generation Core Tensions (active on both 40 GB and 80 GB+ GPUs):**
  1. **Temporal Granularity Chasm & Triple Mechanism Failure** (DiT steps `289–1,149 ms` vs. AR `14–101 ms`; step-level, Green Context SM split, and naive uncoalesced layer-preemption all fail).
  2. **Dynamic Modality-Skew Stranding & Cross-Architecture State Span** (static disaggregation strands GPUs under `80:20 <-> 20:80` skew; transition states span `0.44 MiB` Bridge to `1.91 GiB` MoT KV).
  3. **Tri-Lifecycle HBM Conflict & Multi-Branch CFG State Tree** (persistent dual experts + growing multi-branch KV + millisecond multi-GiB VAE spikes).
- **Capacity-Constrained / Multi-Tenant / PCIe Fallback Regime:**
  - Under tight quotas (`35 GiB` BAGEL, `12 GiB` InternVL-U), larger models, or contended PCIe/Ethernet fabrics, the same unified VMM + router engages drop-clean expert eviction, lazy NUMA-shared `memfd` host mirrors (`0.15 GiB` idle when $\alpha_g=1$), and paced H2D morphing.

### 2.2 Three Refactored OSDI Scientific Tensions (vs. Demoted Engineering Details)

| Tension | Core Scientific Question | Canonical Evidence in `results/` | Demoted out of §3 (Move to §4 Design / §5 Impl) |
| --- | --- | --- | --- |
| **T1: Space / Memory** | Persistent experts + multi-branch CFG KV tree + millisecond 3.5–7.0 GiB VAE spikes span 3 orders of magnitude in lifetime & granularity; uniform `2 MiB` VMM hits an ioctl wall (`197.3 ms`), while uniform `64 MiB` bloats KV fragmentation `32×`. | `01_motivation_and_hardware/memory_concurrency_wall/mot-concurrency-b1-hbm.json` (`b=1`) & `mot-concurrency-hbm.json` (`b=2`), `baseline_oom_and_twostage_shm/motivation-report.json`, `vmm_granularity/vmm-bench-full-carve.json` | CPU PIL PNG loopback latency (`68–180 ms`) and PyTorch bicubic `24`-level drift → **§5 Implementation** (zero-CPU exact loopback). CFG `2×` duplication serves as workload state-tree characterization rather than standalone Insight. |
| **T2: Topology / Placement** | Transition state spans 4 orders of magnitude (`0.44 MiB` InternVL-U bridge vs. `0.96–1.91 GiB` BAGEL KV across turns 0→3) under shifting modality skew (`80:20 <-> 20:80`) and contended multi-tier fabrics (`10.6–11.4 -> 5.54 -> 3.10 -> 1.12 GB/s`), causing static disaggregation stranding and dynamic single-hop ($\gamma=1$) placement inversion. | `01_motivation_and_hardware/topology_8gpu_pcie_numa/singlehop-crossover-probe.json`, `topo-8gpu-report.json`, `fabric_2x8_multinode/m25-multinode-2x8-report.json`, `04_dynamic_workloads_and_sensitivity/phase_shift_360s_q080_and_skew/m23-suite-b-report.json` (`skew_sweep`) | Stock `vLLM-Omni` SHM serialization (`1.5–1.7 s`) → one-line status quo note in §3 intro. 4-way PCIe H2D lock & `98 GiB` duplicate host mirrors → **§4.3 Design** (challenges of local morphing path). |
| **T3: Time / Scheduling** | DiT steps (`279 / 1,116 ms` BAGEL; `106 / 406 ms` InternVL-U) exceed AR TPOT (`14–101 ms`) by `5×–40×`. All 3 baselines fail: (i) step preemption breaks TPOT (1-tok: `1,194 ms` P95 at $1024^2$) or causes a **double-kill** (whole-turn: `1,264 ms` TTFT miss + `8.63 s` mid-DiT freeze); (ii) Green Context SM split cannot partition HBM and slows AR `2.46×` or DiT `1.88×`; (iii) uncoalesced `B=1` layer preemption triggers anti-phase ping-pong (`0.0%` SLO). Ultra-uniform DiT layers/blocks (`<1%` spatial CV across both BAGEL 28L and InternVL-U 20B) expose deterministic sub-step boundaries. | `01_motivation_and_hardware/temporal_preemption_and_green_ctx/whole_turn_1024_and_ivlu_profile.json`, `branch3_cudagraph/branch3_m4_cudagraph_sensitivity.json`, `branch2_green_ctx/branch2_green_ctx_pareto.json`, `coalesce_pingpong_wave_a/r1-coalesce-pingpong.json`, `07_exactness_and_quality/mmvet_218_and_bi_triton/module4-report.json` | — |

### 2.3 Collected & Verified Motivation Supplements (Live `jjjkairos` A100, Build `8c724b5`)

| # | Target Tension | Verified Measurement & Key Findings | Canonical Artifact Path |
| --- | --- | --- | --- |
| **S1** | T1 (VMM) | Full 8-point logarithmic sweep (`2,4,8,16,32,64,128,256 MiB`) confirms clean $O(1/g)$ scaling (`4 GiB` acquire p50: `197.25 -> 90.92 -> 41.92 -> 20.90 -> 10.60 -> 5.43 -> 2.82 -> 1.54 ms`, **`36.3×`** at `64 MiB`; `512 MiB` remap `22.92 -> 0.665 ms`). Direct `TriPoolVMM`: native `64/1024/4096 MiB` Arena-2 acquire **`0.135 / 0.961 / 3.622 ms`**; `64 -> 32×2 MiB` carve p50 **`3.95 ms`**; `32×2 MiB` bundle acquire **`1.72 / 25.85 ms`** (`64/1024 MiB`, `0` overflow); 500-cycle alternating KV+Arena-2 churn stabilizes after warmup (`4` carves in cycles 1–50, **`0` carves in cycles 51–500**, late/early p50 ratio **`1.068×`**). | [`01_motivation_and_hardware/vmm_granularity/vmm-bench-full-carve.json`](./01_motivation_and_hardware/vmm_granularity/vmm-bench-full-carve.json) |
| **S2** | T1 (HBM Wall) | Live `BAGEL-7B-MoT` `1024²` **single-image (`b=1`)** VAE sweep (`C=1..12`): even `b=1` VAE decode spikes **`+3.50 GiB` allocated / `+5.97 GiB` PyTorch reserved** (`33.58 GiB` reserved / `34.58 GiB` NVML before any KV). Unshared (`no_cow`, `1.91 GiB`/sess) survives only `C=1..3` and **OOMs at `C=4`**; CoW (`0.955 GiB`/sess) doubles concurrency (`C=1..6`, **OOM at `C=8`**). | [`01_motivation_and_hardware/memory_concurrency_wall/mot-concurrency-b1-hbm.json`](./01_motivation_and_hardware/memory_concurrency_wall/mot-concurrency-b1-hbm.json) |
| **S3** | T2 (Placement) | Live $8{\times}$A100 `DirectNcclMesh` **single-hop ($\gamma=1$)** crossover: tiny state (`0.44 MiB` InternVL-U bridge / `4.92 MiB` BAGEL T0) ships in **`0.22–0.32 ms` / `0.72–1.93 ms`** across all intra-node regimes (`8.4 / 12.6 ms` Ethernet). Deep BAGEL T3 KV (`978 / 1,303 / 1,954 MiB`) collapses **`3.7×`** under 4-pair cross-socket UPI contention (`11.43 -> 3.10 GB/s/flow`), reaching **`331.2 / 441.0 / 661.2 ms`** intra-node (`923.6 / 1,227.7 / 1,837.0 ms` Ethernet) — decisively inverting past cold (`194.3 ms`) and warm (`48.5–78.8 ms`) local weight morphs. | [`01_motivation_and_hardware/topology_8gpu_pcie_numa/singlehop-crossover-probe.json`](./01_motivation_and_hardware/topology_8gpu_pcie_numa/singlehop-crossover-probe.json) |
| **S4** | T3 (Preemption) | **(a) Layer/block uniformity**: BAGEL 28L 3-way CFG spatial CV = **`0.85%`** (`512²`, `9.99 ms`/L, `279.3 ms`/step) and **`0.60%`** (`1024²`, `39.92 ms`/L, `1,116.3 ms`/step); InternVL-U unloaded AR TPOT = **`40.58 ms`** (`2×` SLO = `81.16 ms`), 20B spatial CV = **`0.93%`** (`512²`: `106.1 ms` step = `1.31×` SLO, `5.31 ms`/blk) and **`0.55%`** (`1024²`: `405.8 ms` step = **`5.00×` SLO**, `20.27 ms`/blk). **(b) Long-AR (`128 tok`, 2 staggered streams, 100% bit-exact)**: at `1024²`, `whole_turn` suffers **`1,264.0 ms` TTFT** (`5.1×` over `250 ms` SLO) + **`8.63 s` mid-DiT freeze** (`17.17 s` DiT wall), `step_1tok` stalls **`1,194 ms` P95 TPOT** / `1,208 ms` TTFT, `layer_b1` gets **`0.0%` TPOT SLO** (`142.1 ms` P95), whereas `layer_b2_coalesced` is the **sole arm passing BOTH TTFT (`110.6 ms`) and `100.0%` TPOT (`96.6 ms` P95 / `100.1 ms` max)** with faster DiT (`16.52 s`, `2.69 s` max gap; at `512²`: `87.0 ms` TTFT, `88.6 ms` P95 TPOT `100%`, `0.97 s` vs. `7.81 s` freeze). | [`01_motivation_and_hardware/temporal_preemption_and_green_ctx/whole_turn_1024_and_ivlu_profile.json`](./01_motivation_and_hardware/temporal_preemption_and_green_ctx/whole_turn_1024_and_ivlu_profile.json) |

---

## 3. Detailed Experiment Inventory by Category

### Category 01: `01_motivation_and_hardware/`

| Subdirectory | Build / Era | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `topology_8gpu_pcie_numa/` | `df6a266`, `8c724b5` | `topo-8gpu-report.json`, `singlehop-crossover-probe.json` | 8×A100 PHB PCIe / 2-NUMA topology; single-hop ($\gamma=1$) `0.44–1,954 MiB` transfer crossover (`11.43 -> 3.10 GB/s/flow` cross-socket UPI collapse: `0.32/1.93 ms` for bridge/T0 vs. `331–661 ms` for BAGEL T3 KV) |
| `fabric_2x8_multinode/` | `v2` / `403e7aa` | `m25-multinode-2x8-report.json` | Canonical 2×8 1 GiB ship calibration: `8.06` intra-half / `7.76` cross-socket / `1.12 GB/s` Ethernet (`phase2_403e7aa/` retains earlier `8.41 / 8.63 / 1.07` baseline) |
| `vmm_granularity/` | `8c724b5`, `v2`, `df6a266` | `vmm-bench-full-carve.json`, `vmm-bench.json` | Full 8-point `2..256 MiB` VMM sweep (`197.3 -> 5.43 -> 1.54 ms`, `36.3×` at `64 MiB`) + live `TriPoolVMM` carve (`3.95 ms`), bundle (`1.72/25.85 ms`), native Arena-2 (`0.135/0.961/3.622 ms`), & 500-cycle churn (`0` post-warmup carves, `1.068×` ratio) |
| `memory_concurrency_wall/` | `8c724b5`, `3cd8760` | `mot-concurrency-b1-hbm.json`, `mot-concurrency-hbm.json` | Live 1×A100 `BAGEL-7B-MoT` concurrency sweep (`1024² b=1`: `+3.50 GiB` alloc / `+5.97 GiB` reserved VAE, No-CoW OOM @ `C=4`, CoW OOM @ `C=8`; `1024² b=2`: `+7.00 GiB` VAE, `49.94%` CoW KV savings) |
| `baseline_oom_and_twostage_shm/` | `3d0f60c` | `motivation-report.json` | Weight breakdown (`27.52 GiB`: `14.19` AR, `12.21` DiT, `0.81` ViT, `0.31` VAE), 4-tier VAE spikes (`512/1024 × b1/b2`), and stock two-stage SHM (`652–656 MiB/turn`, `2.61–2.87 s/turn`) |
| `temporal_preemption_and_green_ctx/` | `8c724b5`, `3cd8760`, `b3b0b49` | `whole_turn_1024_and_ivlu_profile.json`, `branch2_green_ctx/`, `branch3_cudagraph/`, `coalesce_pingpong_wave_a/` | **S4** (`8c724b5`): BAGEL 28L CV (`0.85%/0.60%`), InternVL-U AR `40.58 ms` + 20B CV (`0.93%/0.55%`, `1024²` step `405.8 ms` = `5.0×` SLO), 128-tok 4-arm comparison (`1024²` `whole_turn` `1,264 ms` TTFT + `8.63 s` freeze vs. `layer_b2_coalesced` `110.6 ms` TTFT, `100%` TPOT, `16.52 s` DiT). **Branch 2**: Green Context SM split (`2.46×` AR / `1.88×` DiT slowdown, 0 HBM isolation). **Branch 3**: CUDA-Graph AR (`14.31 ms`, `3.63×`) & Eq. (3) boundary. **Wave-A**: `512²` anti-phase ping-pong (`0% -> 100%` SLO). |
| `mot_supplements_provenance_8c724b5/` | `8c724b5` | `BUILD_INFO.json`, `runtime-facts-{s12,s3,s4}.json` | Immutable build & GPU/package provenance snapshots for S1–S4 runs (`ms-mot-sup-s124-1g-r2`, `ms-mot-sup-s3-8g-r1`, `ms-mot-sup-s4-1g-r2`) |

### Category 02: `02_subsystem_microbenchmarks/`

| Subdirectory | Build / Era | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `pillar1_vmm_and_paging/` | `3cd8760` + `b3b0b49` | `module1-report.json`, `r1-lazy-mirror-shm.json`, `r1-vmm-cudagraph-overhead.json` | `1024²` Step-1 H2D overlap hides `83.5%–91.8%` (`512²`: `17.9%–87.2%`); `1024² b=2` Scoped-VAE `372.29 ms` (0 retries) vs. `505.75 ms` PyTorch (`1.36×`); lazy mirror idle `/dev/shm` delta **`0.018 GiB`** (`12.25 GiB` on-demand); VMM+CUDA Graph TPOT delta **`-0.093 ms`** (`0.0` logit diff) |
| `pillar1_cow_and_loopback/` | `3cd8760` | `module3-report.json` | 4-turn CoW CFG cuts KV `49.9%` (`1,953 -> 978 MiB`, `SSIM=1.0000` in `strict_lossless`); GPU loopback prep `2.64 ms` vs. PIL `75.50 ms` (`28.6×`), decode+prep `43.45` vs. `180.56 ms` (`4.16×`, `0` px diff) |
| `pillar2_dualpath_numa_pacer/` | `3cd8760` (`16c21dd` ref) | `module2-report.json` | Shared NUMA `memfd` `24.5` vs. `98.0 GiB` (`4.0×` active RAM); 4-way H2D aggregate BW conserved (`12.32/24.64 GB/s`), `flock` cuts mean completion `1.59×/1.33×`; dual-path crossover |
| `wave_a_gate_b3b0b49/` & `unit_tests_8c724b5/` | `b3b0b49`, `8c724b5` | `r1-fixes-gate-summary.json`, `ctest*.txt`, `pytest*.txt` | Consolidated Round-1 Wave-A gate summary (all passed) and C++/Python unit-test logs |
| `stage1_calibration_and_probes/` | `v2`, `e1708d7`, `7f4dfb7` | `stage1_gate/stage1-gate-summary.json`, `innov1-probe-report.json`, `innov2-probe-report.json`, `vllm_omni_capability_audit.txt` | Stage-1 1-GPU A100 latency calibration truth (`topology.hpp`), Triton BI probe (`B=1..8`), Green Context + VMM safety probe, upstream `vLLM-Omni` audit |

### Category 03: `03_e2e_bagel_40gb/`

| Subdirectory | Build | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `wave2_qps_sweep/` | `3cd8760` | `m23-suite-a-merged.json`, `per_policy/*`, `WAVE2_MASTER_SUMMARY.md` | 6 policies across `q=0.15..1.10` RPS: MorphServe **0 OOMs** across all QPS, Max Sustainable QPS `0.20` (`95.4% / 90.0%`), `0.40` (`66.0% / 52.5%`), `0.80` (`38.0% / 10.8%`), `1.10` (`28.8% / 5.5%`) |
| `vllm_omni_upstream/` | `3cd8760` | `vllm_omni_q0p{15..1p10}.json` | Zero-hook upstream `vLLM-Omni 0.30.0` (8× 1-GPU replicas): `89.5%/75.0%` @ `0.20`, `22.3%/10.0%` (5 OOM) @ `0.40`, `0.4%/0.6%` (61 OOM, DNF) @ `1.10` |
| `seed_variance_3seeds/` | `3cd8760` | `m23-3seed-variance-report.json` | 3-seed (`2026–2028`) verification at `q=0.20, 0.25`: MorphServe passes 3/3 @ `0.20` (`94.8±0.5% / 87.9±1.9%`) vs. `Prism+TetriServe` 0/3 (`88.1±1.7% / 70.4±5.1%`) |
| `r1_strong_baselines/` | `b3b0b49`, `8c724b5` | `sf_kvswap_lowqps/`, `prism_tetriserve_whole_turn/`, `prism_tetriserve_cow/` | Round-1 fair baselines: `SF+KVSwap` low-QPS (`90.9%/76.3%` @ `0.15`, `78.2%/57.5%` @ `0.20`, 0 OOM); `prism_tetriserve_whole_turn` (`94.1%/88.8%` @ `0.20`, `57.6%/35.0%` @ `0.40`, `38.8%/18.3%` @ `0.80`, `34.6%/14.5%` with 9 OOM @ `1.10`); `prism_tetriserve_cow` (`90.4%/78.8%` @ `0.20`, `57.6%/38.8%` @ `0.40`, `31.8%/10.9%` with `517.1 s` DiT95 @ `1.10`) |
| `r1_sustainable_q0225/` | `8c724b5` | `m23-suite-a-report.json` | Fine-grid sustainable QPS check at `q=0.225` RPS: MorphServe `91.9%` Turn / `78.5%` Session SLO, 0 OOM (`2.69 s` TTFT95, `86.7 ms` TPOT95) |

### Category 04: `04_dynamic_workloads_and_sensitivity/`

| Subdirectory | Build | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `phase_shift_360s_q080_and_skew/` | `3cd8760` (+ `a0895d7` vLLM-Omni) | `m23-suite-b-report.json`, `vanilla_vllm_omni_phase_shift_360s.json` | 360 s phase-shift @ `q=0.80` (MorphServe `35.5%/18.8%`, 0 OOM vs. fixed splits DNF `43–94` OOMs & `vLLM-Omni` `10.4%/5.4%`, 84 OOMs); **15-point `skew_sweep`** (`ar80:20`, `50:50`, `20:80` — SM util `74.7%–79.1%` vs. `Static-Fission` `54.2%–57.4%`); **also holds live 165-session `lossless_parity`** (cross-indexed in Category 07) |
| `phase_shift_360s_q040/` | `3cd8760` | `m23-phase-shift-q040-report.json` | Stationary 360 s phase-shift @ `q=0.40`: MorphServe `68.0%/49.3%` (0 OOM) vs. `27.7%–51.6%` Turn SLO across 6 baselines/splits |
| `phase_shift_360s_q030_r1/` | `8c724b5` | `m23-phase-shift-q030-report.json` | Round-1 stationary phase-shift @ `q=0.30`: MorphServe `74.1%/54.5%` (0 OOM) vs. `prism_tetriserve_whole_turn` `72.0%/55.6%` (0 OOM) vs. `static_nccl_fission` `55.6%/38.4%` (2 OOM) |
| `think_time_sweep/` | `3cd8760` (+ `a0895d7`) | `m23-think-time-report.json`, `recompute_30s_a0895d7/` | `0/5/15/30 s` @ `q=0.60`: MorphServe 0 OOM (`47.2%–58.7%` Turn); KV-swap wins `0–5 s`, recompute edges ahead at `15–30 s` |
| `low_qps_sweep_v2/` | `v2` | `m23-lowqps-slo-report.json` | Ultra-low QPS (`0.05..0.30` RPS) reference sweep |

### Category 05: `05_ablations/`

| Subdirectory | Build | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `bagel_40gb_q040_3seed_r1/` | `8c724b5` | `wave_c1/ablations_q040_3seed_summary.json`, `wave_c2/ablations_q040_3seed_summary.json` | **3-seed (`2026–2028`) lazy-mirror (`0.15 GiB` SHM) LOO ablations @ `q=0.40`**: `Full` `58.3±2.9% / 35.0±4.3%` (`0` OOM, `213.6 s` JCT95); `-Preempt` `40.1±4.2% / 17.5±1.2%` (`23.45 s` TTFT95); `-CoW_only` **DNF `92.9%` (`[8,5,9]` OOMs)**; `-Loopback_only` `0` OOM (`237.6 s` JCT95); `-Coalesce` `57.2±3.6% / 31.3±4.3%` (`234.2 s` JCT95); `-DualPath` `256.7 s` JCT95 (`+20.2%`); `-VMM` `60.9±3.1%` (`0` OOM on 40 GB) |
| `bagel_40gb_q040_wave2/` | `3cd8760` | `m23-ablations-q040-merged.json`, `ablations_q0p4.json` | Wave-2 10-variant single-seed LOO @ `q=0.40` (incl. `no_work_stealing`, `naive_host_offload`) |
| `bagel_40gb_q110_wave2/` | `3cd8760` | `m23-ablations-q110-merged.json`, `per_ablation/*` | Wave-2 11-variant overload LOO @ `q=1.10`: `-Preempt` crashes Turn `3.54×` (`32.2% -> 9.1%`), `-CoW/Loop` `20` OOMs DNF, `-DualPath` JCT95 `+56.9%` (`1,138.8 s`), `-Queue` JCT95 `+24.9%`, `Naive-Off` `139` OOMs DNF |
| `bagel_35gib_vmm_vae_wave2/` | `3cd8760` | `q0p40/ablations_q0p4.json`, `q0p80/ablations_q0p8.json` | 35 GiB quota ablations isolating `-VMM` (`9/19` OOMs DNF) and `-Scoped-VAE` (`3/5` OOMs, `1.35×–1.47×` worse surviving DiT P95) |
| `design_decision_probes_40gb/` | `b2da746` | `arena2_vae_on/`, `no_spec_loopback/` | Controlled 40 GB design-decision probes |

### Category 06: `06_generality_quotas_and_multinode/`

| Subdirectory | Build | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `internvl_u_40gb_and_12gib/` | `3cd8760` | `m24-internvlu-merged.json`, `dual_regime_q160_120/`, `regime_b_12g_q050/` | 40 GB `q=1.60`: MorphServe `66.2%/33.9%` (`2.24 s` TTFT95, `2.37×` vs. Prism, `15.5×` vs. Mono-DP); 12 GiB `q=0.50`: `97.5%/92.5%` (0 OOM, `10.97 GiB` NVML); 12 GiB `q=1.20`: `42.2%/13.9%` (sole 100% survival beating `Static-Fission` `32.6%` & `Naive-Offload` `15.8%`) |
| `bagel_35gib_quota_r1_fixes/` | `b3b0b49` | `morphserve/`, `graceful_admission_coloc/`, `monolithic_kv_swap/` | **Post-fix 35 GiB Arena-2 eviction sizing**: MorphServe achieves **0 OOM** and lifts `q=0.80` Turn SLO from `32.0%` → **`40.5%`** (now beating `-Scoped-VAE`'s `40.2%` and `-VMM`'s `37.7%`; `q=0.40` `56.3%`); `Mono-KVSwap` suffers `29` OOMs DNF; `Graceful-Adm` suffers `8/3` OOMs + `45/94` rejections DNF |
| `bagel_35gib_quota_wave2/` | `3cd8760` | `m23-bagel-35gib-q0p{40,80}-merged.json` | Wave-2 5-policy 35 GiB baseline sweep (all baselines DNF `10–113` OOMs) |
| `multinode_2x8_16gpu/` | `3cd8760` (+ `b856dca` ref) | `m25-multinode-2x8-e2e-report.json`, `pre_wave2_mono_kvswap_b856dca/` | Live $2{\times}8$ (16×A100) Ethernet (`1.13 GB/s`): `q=0.60` `77.9%/54.4%` (0 OOM); `q=1.60` `37.6%/17.1%` (`1.98×` overloaded Turn Goodput scaling, 0 OOM, `<=33` small cross-node ships); `pre_wave2_mono_kvswap_b856dca/` retains 16-GPU `monolithic_kv_swap` reference |

### Category 07: `07_exactness_and_quality/`

| Subdirectory / Cross-Ref | Build | Primary Report | Key Verified Findings |
| --- | --- | --- | --- |
| `mmvet_218_and_bi_triton/` | `3cd8760` | `module4-report.json` | Full 218/218 MM-Vet (`Qwen3-1.7B` judge, 100% parse-OK): cuBLAS `B=1/4 = 58.21% / 58.99%` (`+0.78 pp`, `51.8%` exact seq) vs. BI-Triton `B=1/4 = 56.88% / 56.88%` (`0.00 pp`, **`100.0%` exact seq**, `0.0` max logit diff); also holds Module 4 preemption & `B=1..8` AR microbatch scaling (`5.16×` eager) |
| `active_morph_exactness/` | `b3b0b49` | `r1-morph-exactness.json` | Post-eviction active weight morphing (`alpha: 0.0 -> 1.0`): **100% bit-exact** (`max_abs_diff=0`, `SSIM=1.0`, SHA256 match, exact AR text) on both `BAGEL-7B-MoT` (35 GiB, 28L) and `InternVL-U` (12 GiB, 20L) |
| *(Cross-Ref: Cat. 04)* | `3cd8760` | [`04_dynamic_workloads_and_sensitivity/phase_shift_360s_q080_and_skew/m23-suite-b-report.json`](./04_dynamic_workloads_and_sensitivity/phase_shift_360s_q080_and_skew/m23-suite-b-report.json) | Live 165-session $8{\times}$A100 parity: `B=1` `228/228` AR exact, `288/288` images SHA256-exact (`SSIM=1.0000`, `0.000%` CLIP-T/I & GenEval delta); concurrent `B<=8` `220/228` AR (`96.49%`), `283/288` SHA (`mean SSIM=0.9944`) |

### Archive: `_archive/`

Contains superseded historical runs (`osdi27-v2_superseded/`, `osdi27-r1_superseded/`, `osdi27-r2_superseded/`, `osdi27-r1-fixes-e1252fc_superseded/`) and historical Wave-2 launcher scripts (`runners/`). Retained strictly for audit traceability; never referenced directly by manuscript scripts.

---

## 4. Hygiene & Provenance Policy

- **Prohibited under `results/`**: raw `*.log`, `*.nsys-rep`, `*.sqlite`, checkpoint dumps, or duplicated `vllm_omni_ref/` source trees (`deploy/kairos/scripts/build_stage.sh` also strips them during staging).
- **Required alongside new runs**: retain `BUILD_INFO.json`, `runtime-facts*.json`, and `memory-summary*.json` provenance next to every new JSON artifact placed in `01_`–`07_`.
