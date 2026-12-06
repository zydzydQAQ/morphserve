# MorphServe / Crossfade Experimental Results Ledger (`results/`)

This directory organizes all live **A100-PCIE-40GB** ($1{\times}1$, $1{\times}8$, $2{\times}8$) experimental artifacts into **6 canonical top-level categories** aligned with the OSDI '27 evaluation structure. Expired drafts, superseded `Guard=ON` references, duplicated per-policy slices, launcher `_specs/`, and raw `.log` files have been removed; every retained JSON artifact lives in one canonical location alongside its `BUILD_INFO.json` and `runtime-facts*.json` provenance.

**Global Preemption Policy**: `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) is globally locked across all canonical `ce8ce09` and `e1d49e5` evaluation runs (see [`ablation_study/guard_off_evidence/`](./ablation_study/guard_off_evidence/)).

---

## 1. Top-Level Directory Map (6 Categories — All Complete)

| Category Directory | Status | Scope & Experimental Nature | Primary Paper Sections |
| --- | --- | --- | --- |
| [`motivation/`](./motivation/) | **Canonical (Reused)** | Hardware topology/fabric calibration and §3 motivation profiling across Space (HBM concurrency wall, 8-point VMM sweep + carve/churn), Topology (8×A100 single-hop crossover, 2×8 Ethernet), and Time (BAGEL & InternVL-U granularity chasm, Green Context SM split, CUDA Graph, coalesced preemption) | §3.1–§3.3, Fig. 3, Table 1 |
| [`rate_scale/`](./rate_scale/) | **Canonical (`ce8ce09` + Reused)** | Offered-load (`q`) scaling on 8×A100 `BAGEL-7B-MoT`: same-node `ce8ce09` `Guard=OFF` paired 40 GB (`q=0.15..1.10`, 12 runs) & 35 GiB (`q=0.20..1.10` × 4 policies, 16 runs), plus reused `e1d49e5` 3-seed refs, upstream `vLLM-Omni`, `SF+KVSwap` low-QPS, and Wave-2 merged refs | §6.2, §6.6, Fig. 6, Fig. 9(c) |
| [`slo_scale/`](./slo_scale/) | **Canonical (`ce8ce09` Complete)** | Live online SLO-multiplier sweep on 8×A100 `BAGEL-7B-MoT` (`q=0.40`, 40 GB, `gpu04`, `Guard=OFF`, 18 runs across `(k_ar, k_dit)` in `{(1.8,2.0), (2.0,2.5), (2.0,3.0), (2.5,3.5), (3.0,4.0)}`) | §6.2 / Sensitivity |
| [`bursty_cv/`](./bursty_cv/) | **Canonical (`ce8ce09` Complete)** | Live synthetic heavy-tailed arrival sweep (`Gamma(CV in {1.0, 2.0, 4.0, 6.0})`, `q=0.25`, 40 GB BAGEL, `gpu02`, `Guard=OFF`, 16 runs bypassing 30 s block pacing & winsorization, recording `actual_arrival_cv` & `steady_arrival_cv`) | §6.3 / Burstiness |
| [`ablation_study/`](./ablation_study/) | **Canonical (`ce8ce09` + Reused)** | Same-node `Guard=OFF` 40 GB `q=0.40` LOO ablations (`e1d49e5` 7-arm + `ce8ce09` `no_queue_sched` & `no_m2_dual_path`), complete `ce8ce09` `Guard=OFF` 35 GiB `q=0.80` 5-arm LOO ablations (`-VMM`, `-Scoped-VAE`, `-Dual-Path`, `-Pacer`, `-NUMA`; `24.65` vs `98.15 GiB` mirror DRAM), 2 MiB VMM `Guard=OFF`, `q=1.10` VMM refs, and `Guard=OFF` 2×2 evidence | §6.4, §6.6, Fig. 8, Fig. 9(c) |
| [`other/`](./other/) | **Canonical (`ce8ce09` + Reused)** | Subsystem microbenchmarks (Pillars 1–3, Stage-1 calibration, unit gates), 360 s online phase-shift (`ce8ce09` `Guard=OFF` paired + `e1d49e5` + vLLM-Omni) & think-time sweeps, cross-architecture `InternVL-U` (40 GB + 12 GiB + routing ablation), live $2{\times}8$ (16-GPU) Ethernet scaling, and exactness/MM-Vet quality verification | §4–§5, §6.3, §6.5–§6.6, Fig. 7, Fig. 9(a–b), Tables 2–3 |

---

## 2. Canonical Artifact Inventory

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

### 2.2 `rate_scale/` (Canonical `ce8ce09` + Reused Baselines)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `bagel_40gb/ce8ce09_guard_off/` | `ce8ce09` | **Canonical Primary** | Same-node (`gpu04`) `Guard=OFF` paired `Crossfade` vs. `Prism-WT` across all 6 QPS points (`0.15, 0.20, 0.25, 0.40, 0.80, 1.10`; 12 runs, `0 OOM`, `0 stray`): Crossfade achieves `AR TPOT P95 ≤ 100.1 ms` across all 6 QPS (`63.9–100.1 ms < 101.4 ms`), ties low load (`97.1%` @ `0.15`), leads knee `0.25` (`68.8% vs 65.0%` Sess, `-25.4%` TTFT), leads `0.40` (`62.6% vs 55.5%` Turn, `43.8% vs 30.0%` Sess, `-48.5%` TTFT), leads `0.80` (`46.0% vs 39.9%` Turn, `4.6×` DiT Turn, `-35.1%` JCT P95), and cuts `1.10` JCT P95 by `-36.1%` (while Prism-WT hits 1–2 OOMs at `0.80/1.10`) + provenance & summary |
| `bagel_35gib/ce8ce09_guard_off/` | `ce8ce09` | **Canonical Primary** | Same-node (`gpu02`) `Guard=OFF` 35 GiB quota 4-policy matrix across 4 QPS points (`0.20, 0.40, 0.80, 1.10`; 16 runs, `0 stray`): Crossfade completes `100%` (`0 OOM`) at `0.20/0.40/0.80` (`29–57` TriPool morphs) and `99.2%` (`2/264 OOM`, `64` morphs) at `1.10`, maintaining `AR TPOT P95 = 70.3–96.7 ms < 101.4 ms` everywhere, while every baseline suffers severe OOM DNF (`Prism-WT`: `33/98`, `43/116`, `73/192`, `112/264` OOMs; `Mono-KVSwap`: `28–35` OOMs; `Static-Fis.+Swap`: `6–27` OOMs) + provenance |
| `bagel_40gb/e1d49e5_guard_off/` | `e1d49e5` | **Canonical Ref (3-seed)** | Prior `Guard=OFF` 3-seed (`q=0.20, 0.40`) & single-seed (`q=0.15, 0.25, 0.80, 1.10`) runs + `_audits/` consumed by legacy figure checks |
| `bagel_40gb/vllm_omni_upstream/` | `3cd8760` | **Canonical (Reused)** | Zero-hook upstream `vLLM-Omni 0.30.0` (8× 1-GPU replicas, `q=0.15..1.10` RPS) |
| `bagel_40gb/sf_kvswap_lowqps/` | `b3b0b49` | **Canonical (Reused)** | `static_nccl_fission_kvswap` low-QPS points (`q=0.15, 0.20` RPS: `90.9%/78.2%`, 0 OOM) |
| `bagel_40gb/wave2_qps_sweep/` | `3cd8760` | **Canonical Ref** | Merged report `m23-suite-a-merged.json` & `WAVE2_MASTER_SUMMARY.md` for reusable `Mono-DP`, `Mono-KVSwap`, `SF+Swap`, and `Prism+Tetri (1-tok)` references |
| `bagel_35gib/e1d49e5_q080_guard_off/` | `e1d49e5` | **Canonical Ref** | Prior `e1d49e5` `Guard=OFF` 35 GiB `q=0.80` runs retained for cross-build reproducibility |
| `bagel_35gib/wave2_q040_q080_ref/` | `3cd8760` | **Canonical Ref** | Wave-2 35 GiB quota sweep (`q=0.40, 0.80`) retained for `Mono-DP` & `Prism (1-tok)` DNF reference |

### 2.3 `slo_scale/` (Canonical `ce8ce09` Complete)

- [`slo_scale/bagel_40gb_q040_ce8ce09/`](./slo_scale/bagel_40gb_q040_ce8ce09/) (`18/18 ok`, `gpu04`, `Guard=OFF`): Online synchronized `(k_ar, k_dit)` matrix at `q=0.40` across `{(1.8,2.0), (2.0,2.5), (2.0,3.0), (2.5,3.5), (3.0,4.0)}` × 4 core policies. Crossfade leads Turn SLO by `+8.4 pp` at `(2.0,3.0)` (`63.9% vs 55.5%`), `+10.1 pp` at `(2.5,3.5)` (`70.2% vs 60.1%`), and `+7.6 pp` at `(3.0,4.0)` (`76.9% vs 69.3%`), with `+7.5 to +32.5 pp` Session SLO gain over baselines. See [`slo_scale/README.md`](./slo_scale/README.md).

### 2.4 `bursty_cv/` (Canonical `ce8ce09` Complete)

- [`bursty_cv/bagel_40gb_q025_ce8ce09/`](./bursty_cv/bagel_40gb_q025_ce8ce09/) (`16/16 ok`, `gpu02`, `Guard=OFF`): Independent synthetic `Gamma(CV in {1.0, 2.0, 4.0, 6.0})` sweep at `q=0.25` (realized `actual_arrival_cv = 1.02, 1.78, 3.32, 4.25`) × 4 core policies. Crossfade maintains `AR TPOT P95 < 101.4 ms` (`87.2–99.8 ms`) across all 4 CV points and monotonically widens its lead over `Prism-WT` from `CV=2.0` (`+4.4 pp` Turn / `+6.7 pp` Sess) to `CV=4.0` (`+10.7 pp` Turn / `+17.2 pp` Sess / `+20.1 pp` DiT) and `CV=6.0` (`+10.1 pp` Turn / `+21.9 pp` DiT / `1.64×–2.77×` lower Active-JCT P95). See [`bursty_cv/README.md`](./bursty_cv/README.md).

### 2.5 `ablation_study/` (Canonical `ce8ce09` + Reused — Zero `Guard=ON` Pending)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `bagel_40gb_q040_loo_ce8ce09/` | `ce8ce09` | **Canonical Primary** | Same-node (`gpu04`) `Guard=OFF` `q=0.40` LOO ablations paired with `rate_scale/bagel_40gb/ce8ce09_guard_off/q0p40/morphserve` (`62.6%` Turn / `43.8%` Sess / `95.9 ms` TPOT): `no_queue_sched` drops to `52.9%` (`-9.7 pp` Turn, `-8.8 pp` Sess, `-13.9 pp` DiT, `+38.7%` TTFT); `no_m2_dual_path` raises TPOT P95 to `101.1 ms` (`+5.2 ms`, cliff edge) |
| `bagel_40gb_q040_loo/` | `e1d49e5` | **Canonical (Reused)** | Same-node `Guard=OFF` 7-arm LOO ablation at `q=0.40` (`full_morphserve`, `no_m4_preemption`, `no_ar_coalesce`, `no_cow_only`, `no_loopback_only`, `no_m2_dualpath`, `no_m1_tripool_vmm`) + provenance |
| `bagel_35gib_q080_loo/ce8ce09_guard_off/` | `ce8ce09` | **Canonical Primary** | Complete 5-arm `Guard=OFF` 35 GiB `q=0.80` LOO ablation paired with `rate_scale/bagel_35gib/ce8ce09_guard_off/q0p80/morphserve` (`192/192`, `0 OOM`, `43.3%` Turn / `23.3%` Sess / `24.65 GiB` mirror): `no_m1_tripool_vmm` (`15 OOM`, `12.4%` DiT), `no_m1_scoped_vae` (`3 OOM`), `no_m2_dual_path` (`41.0%` Turn / `17.5%` Sess `-5.8 pp`), `no_pacer_only` (`18.3%` Sess `-5.0 pp`), `no_numa_only` (`36.9%` Turn `-6.4 pp`, `15.8%` Sess `-7.5 pp`, `98.15 GiB` `3.98×` mirror DRAM, `25.8 s` TTFT) + `b2`/`b2r` provenance (retires prior `Guard=ON` ref) |
| `bagel_35gib_q080_loo/h1_tri2mib_35g_guard_off/` | `e1d49e5` | **Canonical (Reused)** | Uniform 2 MiB `Guard=OFF` 35 GiB run (`46.0%` Turn / `21.7%` Session, 0 OOM) + provenance |
| `bagel_35gib_q080_loo/bagel_35gib_vmm_vae_wave2/` | `3cd8760` | **Canonical Ref** | Wave-2 35 GiB `-VMM` & `-Scoped-VAE` ablations at `q=0.40, 0.80` |
| `bagel_40gb_q110_ref/` | `e1d49e5`, `3cd8760` | **Canonical Ref** | `Guard=OFF` `q=1.10` VMM ablation (`full_morphserve_q110` vs. `no_m1_tripool_vmm_q110`, 0 OOM) + Wave-2 `m23-ablations-q110-merged.json` (`Naive-Offload` host mirror DRAM reference) |
| `guard_off_evidence/` | `e1d49e5` | **Canonical (Reused)** | 2×2 DiT-SLO preemption guard ablation (`morphserve`, `no_dit_slo_guard`, `prism_tetriserve_whole_turn`, `prism_tetriserve_wt_guard`) proving why `Guard=OFF` is locked globally |

### 2.6 `other/` (Microbenchmarks, Dynamic Workloads, Cross-Arch, Multi-Node, Exactness)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `phase_shift_and_think/phase_shift_360s_q080_ce8ce09/` | `ce8ce09` | **Canonical Primary** | Same-node (`gpu04`) `Guard=OFF` 360 s phase-shift at `q=0.80`: `Crossfade` (`288/288`, `0 err`, `0 OOM`, `40.8%` Turn, `28.4%` Sess, `11.3%` DiT `2.0×`, `2.47 s` TTFT, `100.3 ms` TPOT, `690.2 s` JCT P95 `-41.5%`) vs. `Prism-WT` (`278/288`, `9 err + 1 OOM`, `39.0%` Turn, `24.9%` Sess, `5.7%` DiT, `3.11 s` TTFT, `1180.7 s` JCT P95) + provenance |
| `phase_shift_and_think/phase_shift_360s_q080_e1d49e5/` | `e1d49e5` | **Canonical (Reused)** | Controlled 360 s online phase-shift at `q=0.80` (`m23-suite-b-report.json`, multi-policy subdirs, `waved_b2a_audit_summary.json`, provenance) |
| `phase_shift_and_think/phase_shift_q080_skew_and_parity/` | `3cd8760`, `a0895d7` | **Canonical (Reused)** | Wave-2 `m23-suite-b-report.json` (15-point `skew_sweep` & live 165-session `lossless_parity`) + verified zero-CO `vanilla_vllm_omni_phase_shift_360s.json` |
| `phase_shift_and_think/phase_shift_360s_q030_ref/` | `8c724b5` | **Canonical Ref** | Stationary 360 s phase-shift reference at `q=0.30` RPS |
| `phase_shift_and_think/think_time_sweep/` | `3cd8760`, `a0895d7` | **Canonical (Reused)** | Think-time sensitivity sweep (`0/5/15/30 s` at `q=0.60`, including `recompute_30s_a0895d7/`) |
| `microbenchmarks/` | `3cd8760`, `b3b0b49`, `8c724b5`, `v2` | **Canonical (Reused)** | Pillar 1–3 isolated microbenchmarks (`pillar1_vmm_and_paging`, `pillar1_cow_and_loopback`, `pillar2_dualpath_numa_pacer`), `stage1_calibration_and_probes`, `wave_a_gate_b3b0b49`, `unit_tests_8c724b5` |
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
- **Required alongside every new run**: preserve `BUILD_INFO.json`, `runtime-facts*.json`, and (where applicable) `memory-summary.json` / `*_batch_summary.json` next to raw JSON artifacts.
- **Figure generator sync**: `../morphserve-writing/scripts/generate_data_figures.py` resolves all Figures 3, 6, 7, 8, and 9 cleanly from this 6-category layout via `resolve_sources()`.
