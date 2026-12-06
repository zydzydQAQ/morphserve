# MorphServe / Crossfade Experimental Results Ledger (`results/`)

This directory organizes all live **A100-PCIE-40GB** ($1{\times}1$, $1{\times}8$, $2{\times}8$) experimental artifacts into **6 canonical top-level categories** aligned with the OSDI '27 evaluation structure. Expired drafts, duplicated per-policy slices, launcher `_specs/`, and raw `.log` files have been removed; every retained JSON artifact lives in one canonical location alongside its `BUILD_INFO.json` and `runtime-facts*.json` provenance.

**Global Preemption Policy**: `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) is globally locked across all new evaluation runs (see [`ablation_study/guard_off_evidence/`](./ablation_study/guard_off_evidence/)). Transitional `Guard=ON` artifacts kept temporarily for reference are explicitly marked as **pending `Guard=OFF` rerun**.

---

## 1. Top-Level Directory Map (6 Categories)

| Category Directory | Status | Scope & Experimental Nature | Primary Paper Sections |
| --- | --- | --- | --- |
| [`motivation/`](./motivation/) | **Canonical (Reused)** | Hardware topology/fabric calibration and §3 motivation profiling across Space (HBM concurrency wall, 8-point VMM sweep + carve/churn), Topology (8×A100 single-hop crossover, 2×8 Ethernet), and Time (BAGEL & InternVL-U granularity chasm, Green Context SM split, CUDA Graph, coalesced preemption) | §3.1–§3.3, Fig. 3, Table 1 |
| [`rate_scale/`](./rate_scale/) | **Canonical + Partial Rerun** | Offered-load (`q`) scaling on 8×A100 `BAGEL-7B-MoT` (`40 GB` across `q=0.15..1.10` RPS and `35 GiB` quota at `q=0.80` RPS), consolidating `e1d49e5` `Guard=OFF` runs, upstream `vLLM-Omni`, `SF+KVSwap` low-QPS, and Wave-2 merged references | §6.2, §6.6, Fig. 6, Fig. 9(c) |
| [`slo_scale/`](./slo_scale/) | **Pending Tier-1** | Planned online SLO-multiplier sweep (`q=0.40`, 40 GB BAGEL, 5 core policies, `Guard=OFF`, synced `(k_ar, k_dit)` in `{(1.8,2.0), (2.0,2.5), (2.0,3.0)*, (2.5,3.5), (3.0,4.0)}`; default `(2.0,3.0)*` reused from `rate_scale/`) | §6.2 / Sensitivity |
| [`bursty_cv/`](./bursty_cv/) | **Pending Tier-1** | Planned synthetic heavy-tailed arrival sweep (`Gamma(CV in {1.0, 2.0, 4.0, 6.0})`, `q=0.25`, 40 GB BAGEL, 5 core policies, `Guard=OFF`, bypassing 30 s block pacing & winsorization, recording `actual_arrival_cv`) | §6.3 / Burstiness |
| [`ablation_study/`](./ablation_study/) | **Canonical + Pending 35 GiB Rerun** | Same-node `e1d49e5` `Guard=OFF` 40 GB LOO ablations (`q=0.40`), `q=1.10` VMM & Wave-2 overload references, 35 GiB LOO ablations (2 MiB `Guard=OFF`, Wave-2 `-VMM`/`-Scoped-VAE`, transitional Wave-D `Guard=ON` routing/NUMA refs pending `Guard=OFF` rerun), and `Guard=OFF` evidence | §6.4, §6.6, Fig. 8, Fig. 9(c) |
| [`other/`](./other/) | **Canonical (Reused)** | Subsystem microbenchmarks (Pillars 1–3, Stage-1 calibration, unit gates), 360 s online phase-shift & think-time sweeps, cross-architecture `InternVL-U` (40 GB + 12 GiB + routing ablation), live $2{\times}8$ (16-GPU) Ethernet scaling, and exactness/MM-Vet quality verification | §4–§5, §6.3, §6.5–§6.6, Fig. 7, Fig. 9(a–b), Tables 2–3 |

---

## 2. Reused Canonical Artifacts vs. Pending Tier-1 Runs

### 2.1 `motivation/` (Complete, Reused)

| Subdirectory | Build / Era | Primary Artifacts | Key Verified Findings |
| --- | --- | --- | --- |
| `vmm_granularity/` | `8c724b5`, `v2`, `df6a266` | `vmm-bench-full-carve.json`, `vmm-bench.json`, `phase0_df6a266/` | Full 8-point `2..256 MiB` VMM sweep (`197.25 -> 5.43 -> 1.54 ms`, `36.3×` at `64 MiB`) + live `TriPoolVMM` carve (`3.95 ms`), bundle (`1.72/25.85 ms`), and 500-cycle churn (`0` post-warmup carves, `1.068×` ratio) |
| `memory_concurrency_wall/` | `8c724b5`, `3cd8760` | `mot-concurrency-b1-hbm.json`, `mot-concurrency-hbm.json` | Live 1×A100 `BAGEL-7B-MoT` concurrency sweep (`1024² b=1`: `+3.50 GiB` alloc / `+5.97 GiB` reserved VAE, No-CoW OOM @ `C=4`, CoW OOM @ `C=8`; `b=2`: `+7.00 GiB` VAE, `49.94%` CoW KV savings) |
| `baseline_oom_and_twostage_shm/` | `3d0f60c` | `motivation-report.json`, `part1_single/`, `part2_twostage/` | Static weight breakdown (`27.52 GiB`), 4-tier VAE spikes (`512/1024 × b1/b2`), and stock two-stage SHM (`652–656 MiB/turn`, `2.61–2.87 s/turn`) |
| `topology_8gpu_pcie_numa/` | `df6a266`, `8c724b5` | `topo-8gpu-report.json`, `singlehop-crossover-probe.json`, `nccl-p2p-raw.json` | 8×A100 PHB PCIe / 2-NUMA topology; single-hop ($\gamma=1$) crossover (`11.43 -> 3.10 GB/s/flow` 4-pair cross-socket UPI collapse: `0.32/1.93 ms` for bridge/T0 vs. `331–661 ms` for BAGEL T3 KV) |
| `fabric_2x8_multinode/` | `v2`, `403e7aa` | `m25-multinode-2x8-report.json`, `phase2_403e7aa/` | Canonical $2{\times}8$ 1 GiB ship calibration: `8.06` intra-half / `7.76` cross-socket / `1.12 GB/s` inter-node Ethernet |
| `temporal_preemption_and_green_ctx/` | `8c724b5`, `3cd8760`, `b3b0b49` | `whole_turn_1024_and_ivlu_profile.json`, `branch2_green_ctx/`, `branch3_cudagraph/`, `coalesce_pingpong_wave_a/` | Cross-arch layer/block CV (`<1%` across BAGEL 28L & InternVL-U 20B), 128-tok 4-arm preemption (`layer_b2_coalesced` sole arm passing both TTFT & 100% TPOT), Green Context SM split (`2.46×` AR / `1.88×` DiT slowdown), CUDA-Graph AR (`14.31 ms`), and anti-phase ping-pong (`0% -> 100%` SLO) |
| `mot_supplements_provenance_8c724b5/` | `8c724b5` | `BUILD_INFO.json`, `runtime-facts-{s12,s3,s4}.json` | Immutable build & GPU provenance for S1–S4 runs |

### 2.2 `rate_scale/` (Consolidated `e1d49e5` `Guard=OFF` + Baselines)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `bagel_40gb/e1d49e5_guard_off/q015_025/` | `e1d49e5` | **Canonical (Reused)** | `Guard=OFF` `morphserve_guard_off` & `prism_wt_guard_off` at `q=0.15, 0.25` RPS (`95.0%/83.5%` vs. `97.5%/85.5%` Turn SLO, 0 OOM) + provenance |
| `bagel_40gb/e1d49e5_guard_off/q020_3seed/` | `e1d49e5` | **Canonical (Reused)** | 3-seed (`2026–2028`) `Guard=OFF` at `q=0.20` RPS: `morphserve_guard_off` (`92.8±1.2%`), `prism_wt_guard_off` (`94.8±1.5%`), `monolithic_kv_swap` (`88.7%`) + provenance |
| `bagel_40gb/e1d49e5_guard_off/q040_3seed/` | `e1d49e5` | **Canonical (Reused)** | 3-seed (`2026–2028`) `Guard=OFF` at `q=0.40` RPS (also reused as `(2.0,3.0)*` default anchor for `slo_scale/`): `morphserve_guard_off` (`60.8%`), `prism_tetriserve_whole_turn` (`57.5%`), `monolithic_kv_swap` (`41.8%`), plus `prism_wt_guard_off` (seed 2026) + provenance |
| `bagel_40gb/e1d49e5_guard_off/q080/` | `e1d49e5` | **Canonical (Reused)** | `Guard=OFF` at `q=0.80` RPS: `morphserve_guard_off` (`43.8%`), `prism_wt_guard_off` (`44.1%`), `monolithic_kv_swap` (`12.7%`), `static_nccl_fission_kvswap` (`24.8%`, 2 OOM), plus `h2_bagel40g_q080_guard_off/` (`46.3%` Turn / `27.5%` Session, 0 OOM) + provenance |
| `bagel_40gb/e1d49e5_guard_off/q110/` | `e1d49e5` | **Canonical (Reused)** | Same-node `Guard=OFF` at `q=1.10` RPS: `morphserve_guard_off` (`42.1%`, 0 OOM), `prism_wt_guard_off` (`39.8%`, 0 OOM) + provenance |
| `bagel_40gb/e1d49e5_guard_off/_audits/` | `e1d49e5` | **Canonical (Reused)** | Compact audit summaries (`waved_b1_audit_summary.json`, `wavee_audit_summary.json`, `wavef_audit_summary.json`) consumed by `generate_data_figures.py` |
| `bagel_40gb/vllm_omni_upstream/` | `3cd8760` | **Canonical (Reused)** | Zero-hook upstream `vLLM-Omni 0.30.0` (8× 1-GPU replicas, `q=0.15..1.10` RPS) |
| `bagel_40gb/sf_kvswap_lowqps/` | `b3b0b49` | **Canonical (Reused)** | `static_nccl_fission_kvswap` low-QPS points (`q=0.15, 0.20` RPS: `90.9%/78.2%`, 0 OOM) |
| `bagel_40gb/wave2_qps_sweep/` | `3cd8760` | **Canonical Ref** | Merged report `m23-suite-a-merged.json` & `WAVE2_MASTER_SUMMARY.md` for reusable `Mono-DP`, `Mono-KVSwap`, `SF+Swap`, and `Prism+Tetri (1-tok)` references |
| `bagel_35gib/e1d49e5_q080_guard_off/` | `e1d49e5` | **Canonical (Reused)** | `BAGEL-7B-MoT` 35 GiB quota at `q=0.80`: `morphserve_guard_off` (`46.0%` Turn / `19.2%` Session, 0 OOM), `prism_tetriserve_whole_turn` (`38.0%`, 75 OOM DNF), `static_nccl_fission_kvswap` (`24.2%`, 12 OOM DNF) + provenance |
| `bagel_35gib/wave2_q040_q080_ref/` | `3cd8760` | **Transitional Ref** | Wave-2 35 GiB quota sweep (`q=0.40, 0.80`) retained as `Mono-DP` / `Mono-KVSwap` / `Prism (1-tok)` DNF reference |

### 2.3 `slo_scale/` (Pending Tier-1)

- See [`slo_scale/README.md`](./slo_scale/README.md) for the planned online `(k_ar, k_dit)` matrix at `q=0.40` RPS (40 GB BAGEL, 5 core policies, `Guard=OFF`, reusing `(2.0, 3.0)*` from `rate_scale/bagel_40gb/e1d49e5_guard_off/q040_3seed/`).

### 2.4 `bursty_cv/` (Pending Tier-1)

- See [`bursty_cv/README.md`](./bursty_cv/README.md) for the planned synthetic `Gamma(CV in {1.0, 2.0, 4.0, 6.0})` bursty-arrival matrix at `q=0.25` RPS (40 GB BAGEL, 5 core policies, `Guard=OFF`, bypassing 30 s block pacing & winsorization, recording `actual_arrival_cv`).

### 2.5 `ablation_study/` (Canonical + Pending 35 GiB `Guard=OFF` Rerun)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `bagel_40gb_q040_loo/` | `e1d49e5` | **Canonical (Reused)** | Same-node `Guard=OFF` 7-arm LOO ablation at `q=0.40` (`full_morphserve`, `no_m4_preemption`, `no_ar_coalesce`, `no_cow_only`, `no_loopback_only`, `no_m2_dualpath`, `no_m1_tripool_vmm`) + provenance |
| `bagel_40gb_q110_ref/` | `e1d49e5`, `3cd8760` | **Canonical Ref** | `Guard=OFF` `q=1.10` VMM ablation (`full_morphserve_q110` vs. `no_m1_tripool_vmm_q110`, 0 OOM) + Wave-2 `m23-ablations-q110-merged.json` (`Naive-Offload` host mirror DRAM reference) |
| `bagel_35gib_q080_loo/h1_tri2mib_35g_guard_off/` | `e1d49e5` | **Canonical (Reused)** | Uniform 2 MiB `Guard=OFF` 35 GiB run (`46.0%` Turn / `21.7%` Session, 0 OOM) + provenance |
| `bagel_35gib_q080_loo/bagel_35gib_vmm_vae_wave2/` | `3cd8760` | **Canonical Ref** | Wave-2 35 GiB `-VMM` & `-Scoped-VAE` ablations at `q=0.40, 0.80` |
| `bagel_35gib_q080_loo/waved_guard_on_ref_pending_rerun/` | `e1d49e5` | **Transitional (`Guard=ON`, Pending `Guard=OFF` Rerun)** | Wave-D 35 GiB Pillar-2 routing/NUMA arms (`morphserve`, `no_m2_dualpath`, `no_pacer_only`, `no_numa_only`; `24.65 GiB` shared vs. `98.15 GiB` `-NUMA` host mirror DRAM). Marked pending `Guard=OFF` rerun. |
| `guard_off_evidence/` | `e1d49e5` | **Canonical (Reused)** | 2×2 DiT-SLO preemption guard ablation (`morphserve`, `no_dit_slo_guard`, `prism_tetriserve_whole_turn`, `prism_tetriserve_wt_guard`) proving why `Guard=OFF` is locked globally |

### 2.6 `other/` (Microbenchmarks, Dynamic Workloads, Cross-Arch, Multi-Node, Exactness)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `microbenchmarks/` | `3cd8760`, `b3b0b49`, `8c724b5`, `v2` | **Canonical (Reused)** | Pillar 1–3 isolated microbenchmarks (`pillar1_vmm_and_paging`, `pillar1_cow_and_loopback`, `pillar2_dualpath_numa_pacer`), `stage1_calibration_and_probes`, `wave_a_gate_b3b0b49`, `unit_tests_8c724b5` |
| `phase_shift_and_think/phase_shift_360s_q080_e1d49e5/` | `e1d49e5` | **Canonical (Reused)** | Controlled 360 s online phase-shift at `q=0.80` (`m23-suite-b-report.json`, per-policy subdirs, `waved_b2a_audit_summary.json`, provenance) |
| `phase_shift_and_think/phase_shift_q080_skew_and_parity/` | `3cd8760`, `a0895d7` | **Canonical (Reused)** | Wave-2 `m23-suite-b-report.json` (15-point `skew_sweep` & live 165-session `lossless_parity`) + verified zero-CO `vanilla_vllm_omni_phase_shift_360s.json` |
| `phase_shift_and_think/phase_shift_360s_q030_ref/` | `8c724b5` | **Canonical Ref** | Stationary 360 s phase-shift reference at `q=0.30` RPS |
| `phase_shift_and_think/think_time_sweep/` | `3cd8760`, `a0895d7` | **Canonical (Reused)** | Think-time sensitivity sweep (`0/5/15/30 s` at `q=0.60`, including `recompute_30s_a0895d7/`) |
| `internvl_u/wave2_40gb_and_12gib/` | `3cd8760` | **Canonical (Reused)** | Cross-architecture `InternVL-U` 8×A100 (`40 GB q=1.60`, `12 GiB q=0.50`, `12 GiB q=1.20`; `m24-internvlu-merged.json`) |
| `internvl_u/e1d49e5_routing_ablation/` | `e1d49e5` | **Canonical (Reused)** | Paired `InternVL-U` 40 GB `q=1.60` routing-vs-preemption ablation (`morphserve` vs. `no_m2_dualpath`) + provenance |
| `multinode_2x8/e1d49e5_q160_guard_off/` | `e1d49e5` | **Canonical (Reused)** | Live $2{\times}8$ (16×A100) Ethernet `q=1.60`: `waveg_g3_guard_off/` (`morphserve_guard_off`: `44.8%` Turn / `26.3%` Session, 0 OOM) + `waved_b3/` (5-policy report + `waved_b3_audit_summary.json`) + provenance |
| `multinode_2x8/wave2_q060_and_mono_ref/` | `3cd8760`, `b856dca` | **Canonical Ref** | Wave-2 $2{\times}8$ `q=0.60` & `q=1.60` reference + `pre_wave2_mono_kvswap_b856dca/` |
| `exactness/mmvet_218_and_bi_triton/` | `3cd8760` | **Canonical (Reused)** | Full 218/218 MM-Vet (`cuBLAS` vs. `BI-Triton`: `100.0%` exact seq, `0.0` max logit diff) + Module 4 preemption & `B=1..8` microbatch scaling |
| `exactness/active_morph_exactness/` | `b3b0b49` | **Canonical (Reused)** | Post-eviction active weight morphing (`alpha: 0.0 -> 1.0`) bit-exactness on BAGEL 35 GiB & InternVL-U 12 GiB (`max_abs_diff=0`, `SSIM=1.0`, SHA256 exact) |
| `exactness/eager_bi_bagel_1x1/` | `e1d49e5` | **Canonical (Reused)** | Production eager batch-invariant interceptor probe (`eager-bi-probe-report.json`) + provenance |

---

## 3. Hygiene & Provenance Policy

- **Exactly 6 top-level data directories**: `motivation/`, `rate_scale/`, `slo_scale/`, `bursty_cv/`, `ablation_study/`, `other/` (+ `README.md`).
- **Prohibited under `results/`**: raw `*.log`, `*.pyc`, `*.nsys-rep`, `*.sqlite`, launcher `_specs/` directories, checkpoint dumps, or duplicated per-policy slices already consolidated in merged reports.
- **Required alongside every new run**: preserve `BUILD_INFO.json`, `runtime-facts*.json`, and (where applicable) `kairos-job-provenance.json` next to raw JSON artifacts.
- **Figure generator sync**: `../morphserve-writing/scripts/generate_data_figures.py` resolves all Figures 3, 6, 7, 8, and 9 directly from this 6-category layout via `resolve_sources()`.
