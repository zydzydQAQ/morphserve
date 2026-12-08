# MorphServe / Crossfade Experimental Results Ledger (`results/`)

This directory organizes all live **A100-PCIE-40GB** ($1{\times}1$, $1{\times}8$, $2{\times}8$) experimental artifacts into **6 canonical top-level categories** aligned with the OSDI '27 evaluation structure. Expired drafts, superseded `Guard=ON` references, duplicated per-policy slices, launcher `_specs/`, and raw `.log` files have been removed; every retained JSON artifact lives in one canonical location alongside its `BUILD_INFO.json` and `runtime-facts*.json` provenance.

**OSDI '27 Final Canonical Dataset (`3e40884` / `d7c0e5f` / `04ae332`, Uniform `Guard=OFF`, Un-Smoothed `dual_trace` $\text{CV}=2.24\text{--}3.28$)**:
- **Primary 40 GB `rate_scale/`**: [`rate_scale/bagel_40gb/3e40884_osdi27_final/`](./rate_scale/bagel_40gb/3e40884_osdi27_final/) + [`rate_scale/bagel_40gb/vllm_omni_upstream_04ae332/`](./rate_scale/bagel_40gb/vllm_omni_upstream_04ae332/) — full 6-QPS (`0.15..1.10` RPS) sweep across all 5 core Route-A policies + symmetric `Prism-WT+Queue` (equalized `2,816 MiB` non-VAE PyTorch floor) + 3-seed `{2026,2027,2028}` error bars at `q=0.40`. `Crossfade` sweeps 6/6 points with `0/0 OOM`, sole system clearing $\ge 90/80\%$ at `q=0.15` (`92.1/85.0%`), `64.3±1.9% / 44.6±0.7%` 3-seed at `q=0.40`, and `46.5/24.2%` at `q=1.10` (vs. `Prism-WT+Queue` `25/42 OOM DNF` and `vLLM-Omni` `35/54 OOM DNF`).
- **Online `slo_scale/` & `bursty_cv/`**: [`slo_scale/bagel_40gb_q040_3e40884/`](./slo_scale/bagel_40gb_q040_3e40884/) (4/4 sweep `(1.8,2.0)..(3.0,4.0)`, `+10.1..+15.6 pp`, `0/0 OOM`) and [`bursty_cv/bagel_40gb_q025_3e40884/`](./bursty_cv/bagel_40gb_q025_3e40884/) (`Gamma(CV in {2,4,6})` 3-way pairing vs. `Prism-WT` & `Prism-WT+Queue`, 3/3 sweep, `0/0 OOM`).
- **Native 40 GB `b=2` VAE & 35 GiB `BAGEL` C2 Proof Pack**: [`ablation_study/bagel_40gb_b2_vae_q040_3e40884/`](./ablation_study/bagel_40gb_b2_vae_q040_3e40884/) (`Crossfade 64.7/47.5% 0/0 OOM` vs. `-VMM 3/4 OOM` & `Prism-WT 52.1/26.3%`), [`rate_scale/bagel_35gib/3e40884_osdi27_final/`](./rate_scale/bagel_35gib/3e40884_osdi27_final/) (`q=0.20..1.10`, `0` steady OOM / `0` VMM overflow vs. `Prism-WT` `25..52` steady OOMs), and [`ablation_study/bagel_35gib_q080_loo/3e40884_osdi27_final/`](./ablation_study/bagel_35gib_q080_loo/3e40884_osdi27_final/) (`64+2 MiB` `13.39 s` TTFT vs. `uniform_2mib` `22.17 s` [`+65.6%`], `-Scoped-VAE` `2/4 OOM`, `-VMM` `12/19 OOM DNF`).
- **40 GB 9×LOO & 360 s Phase-Shift**: [`ablation_study/bagel_40gb_q040_loo_d7c0e5f/`](./ablation_study/bagel_40gb_q040_loo_d7c0e5f/) (`9/9` LOO isolating `-AllPreempt`, `-SubStep`, `-Coalesce`, `-Queue`, `-CoW` [`6/8 OOM`], `-Loopback`, `-Dual-Path`, `-VMM`) and [`other/phase_shift_and_think/phase_shift_360s_q080_d7c0e5f/`](./other/phase_shift_and_think/phase_shift_360s_q080_d7c0e5f/) (`6/6` policies: `Crossfade 44.7/30.7%`, `80.7%` SM util, `702.2 s` JCT, `0/0 OOM` vs. `Prism-WT+Queue 43/43 OOM DNF`, `Prism-WT 1,637 s`, `6U:2G 2,507 s`).
- **Live `2×8` Ethernet (`Guard=OFF`)**: [`other/multinode_2x8/3e40884_q160_guard_off/`](./other/multinode_2x8/3e40884_q160_guard_off/) (`Crossfade 46.1/27.1%`, `2.233 turns/s` [`1.971×` / `98.5%` weak scaling], `494.4 s` JCT, `32` cross-node ships $\le 8.15\text{ MiB}$, `0/0 OOM` vs. `Prism-WT 36.6/19.6%`, `795.8 s` JCT).
- **1×A100 Supplements**: [`motivation/temporal_preemption_and_green_ctx/branch3_cudagraph/osdi27_cg_cfg_branch_preempt.json`](./motivation/temporal_preemption_and_green_ctx/branch3_cudagraph/osdi27_cg_cfg_branch_preempt.json) (`1024²` CG per-CFG-branch `14.24 ms` / sub-layer `9.34 ms`, `100%/98.9%` SLO), [`motivation/multiturn_input_breakdown/mot-multiturn-breakdown.json`](./motivation/multiturn_input_breakdown/mot-multiturn-breakdown.json), and [`other/exactness/mmvet_218_and_bi_triton/mmvet_218_qwen3_1p7b_reparsed_summary.json`](./other/exactness/mmvet_218_and_bi_triton/mmvet_218_qwen3_1p7b_reparsed_summary.json) (`218/218` 100% parsed).

**Prior Archive Provenance (`0bf5c52` / `ce8ce09` / `e1d49e5`)**: Retained below for historical reproducibility and reused microbenchmarks / `InternVL-U` / think-time / exactness baselines.

---

## 1. Top-Level Directory Map (6 Categories — All Complete)

| Category Directory | Status | Scope & Experimental Nature | Primary Paper Sections |
| --- | --- | --- | --- |
| [`motivation/`](./motivation/) | **Canonical (Reused)** | Hardware topology/fabric calibration and §3 motivation profiling across Space (HBM concurrency wall, 8-point VMM sweep + carve/churn), Topology (8×A100 single-hop crossover, 2×8 Ethernet), and Time (BAGEL & InternVL-U granularity chasm, Green Context SM split, CUDA Graph, coalesced preemption) | §3.1–§3.3, Fig. 3, Table 1 |
| [`rate_scale/`](./rate_scale/) | **Canonical (`0bf5c52` Primary + `ce8ce09`/Reused)** | Offered-load (`q`) scaling on 8×A100 `BAGEL-7B-MoT`: same-node **`0bf5c52` Route-A** `Guard=OFF` paired 40 GB (`q=0.15..1.10`, 12 runs, FCFS `Prism-WT`) & 35 GiB (`q=0.20..1.10`, 10 runs incl. 4-policy `q=0.80`), plus pre-Route-A `ce8ce09` archives, reused `e1d49e5` 3-seed refs, upstream `vLLM-Omni`, `SF+KVSwap` low-QPS, and Wave-2 merged refs | §6.2, §6.6, Fig. 6, Fig. 9(c) |
| [`slo_scale/`](./slo_scale/) | **Canonical (`0bf5c52` Primary + `ce8ce09` Ref)** | Live online SLO-multiplier sweep on 8×A100 `BAGEL-7B-MoT` (`q=0.40`, 40 GB, `gpu04`, `Guard=OFF`): **`0bf5c52`** paired `Crossfade` vs. FCFS `Prism-WT` (10 runs, 5/5 clean sweep across `(1.8,2.0)..(3.0,4.0)`, `+3.3 to +19.7 pp` Steady Turn, `+1.3 to +23.7 pp` Session, `+8.8 to +27.0 pp` DiT Turn) + `ce8ce09` 4-policy archive (18 runs) | §6.2 / Sensitivity |
| [`bursty_cv/`](./bursty_cv/) | **Canonical (`0bf5c52` Primary + `ce8ce09` Ref)** | Live synthetic heavy-tailed arrival sweep (`Gamma(CV in {1.0, 2.0, 4.0, 6.0})`, `q=0.25`, 40 GB BAGEL, `Guard=OFF`): **`0bf5c52`** paired `Crossfade` vs. FCFS `Prism-WT` (8 runs, 4/4 monotonic sweep: `+3.0 -> +5.3 -> +9.0 -> +14.9 pp` Steady Turn, `+3.9 -> +14.6 pp` Session, `+5.7 -> +27.4 pp` DiT Turn, `3.26×` lower Active-JCT P95 at `CV=6.0`) + `ce8ce09` 4-policy archive (16 runs) | §6.3 / Burstiness |
| [`ablation_study/`](./ablation_study/) | **Canonical (`0bf5c52` Primary + `ce8ce09`/Reused)** | Same-node `Guard=OFF` **`0bf5c52`** 35 GiB `q=0.80` 5-arm LOO ablations (`-VMM`, `-Scoped-VAE`, `-Dual-Path`, `-Pacer`, `-NUMA`; Full `48.9%` All-Turn / `45.2%` Steady Turn / `0 OOM` beats `-Scoped-VAE` by `+9.8 pp` All-Turn / `+5.5 pp` Steady Turn / `0 vs 6 OOM`, and `24.65` vs `98.15 GiB` mirror DRAM for NUMA), plus 40 GB `q=0.40` LOO (`e1d49e5` 7-arm + `ce8ce09` `no_queue_sched`/`no_m2_dual_path`), 2 MiB VMM `Guard=OFF`, `q=1.10` VMM refs, and `Guard=OFF` 2×2 evidence | §6.4, §6.6, Fig. 8, Fig. 9(c) |
| [`other/`](./other/) | **Canonical (`0bf5c52` + `ce8ce09`/Reused)** | Subsystem microbenchmarks (Pillars 1–3, Stage-1 calibration, unit gates), 360 s online phase-shift (**`0bf5c52`** `Guard=OFF` paired with FCFS `Prism-WT`: `3.36×` lower JCT P95 + `ce8ce09`/`e1d49e5`/vLLM-Omni) & think-time sweeps, cross-architecture `InternVL-U` (40 GB + 12 GiB + routing ablation), live $2{\times}8$ (16-GPU) Ethernet scaling, and exactness/MM-Vet quality verification | §4–§5, §6.3, §6.5–§6.6, Fig. 7, Fig. 9(a–b), Tables 2–3 |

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

### 2.2 `rate_scale/` (Canonical `0bf5c52` Primary + `ce8ce09`/Reused Baselines)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `bagel_40gb/0bf5c52_guard_off/` | **`0bf5c52`** | **Canonical Primary (Route A)** | Same-node (`gpu04`) `Guard=OFF` paired `Crossfade` (`memory_slack`) vs. fair FCFS `Prism-WT` (`fcfs`) across all 6 QPS points (`0.15..1.10`; 12 runs, `0 OOM`, `0 stray`): `AR TPOT P95 ≤ 96.8 ms < 101.4 ms` everywhere; leads `0.25` (`+2.1 pp` Steady Turn, `+3.7 pp` Sess, `1.8×` faster TTFT), `0.40` (`62.2% vs 51.7%` Steady Turn **`+10.5 pp`**, `69.0% vs 54.8%` All-Turn **`+14.2 pp`**, `42.5% vs 36.3%` Sess), `0.80` (`47.4% vs 38.0%` Steady Turn **`+9.4 pp`**, `25.8% vs 17.5%` Sess, `4.6×` DiT, `+20.0 pp` AR), and `1.10` (`41.2% vs 37.0%` Steady Turn **`+4.2 pp`**, `4.1×` DiT, `+12.9 pp` AR, `-29.9%` JCT95) + provenance |
| `bagel_35gib/0bf5c52_guard_off/` | **`0bf5c52`** | **Canonical Primary (Route A)** | Same-node (`gpu02`) `Guard=OFF` 35 GiB quota (`q=0.20, 0.40, 0.80 [4 policies], 1.10`; 10 runs, `0 stray`): Crossfade achieves `100%` steady survival (`0 steady OOM`) across all 4 QPS points (`0/98`, `1 non-steady/116`, `0/192`, `0/264` total OOM), cuts `q=0.20` expert reloads `36×` (`691 -> 19`) and `q=0.80` `evTr` by `31%` (`1321 -> 911`, TTFT95 `19.75 -> 10.14 s`), and beats FCFS `Prism-WT` by `+9.1 pp` Steady Turn (`45.2% vs 36.1%`, `0 vs 63 OOM`), `Static-Fis.+Swap` by `1.88×` (`24.0%`, `14 OOM`), and `Mono-KVSwap` by `23.8×` (`1.9%`, `52 OOM`) at `q=0.80` + provenance |
| `bagel_40gb/ce8ce09_guard_off/` | `ce8ce09` | **Pre-Route-A Archive** | Prior `Guard=OFF` 40 GB paired `q=0.15..1.10` (12 runs; baselines shared `memory_slack` queue) retained for before/after Route-A provenance |
| `bagel_35gib/ce8ce09_guard_off/` | `ce8ce09` | **Pre-Route-A Archive** | Prior `Guard=OFF` 35 GiB 4-policy matrix (`q=0.20..1.10`, 16 runs; pre-Fix-A1/A2) retained for secondary `Mono-KVSwap`/`SF+Swap` points and before/after provenance |
| `bagel_40gb/e1d49e5_guard_off/` | `e1d49e5` | **Canonical Ref (3-seed)** | Prior `Guard=OFF` 3-seed (`q=0.20, 0.40`) & single-seed (`q=0.15, 0.25, 0.80, 1.10`) runs + `_audits/` consumed by legacy figure checks |
| `bagel_40gb/vllm_omni_upstream/` | `3cd8760` | **Canonical (Reused)** | Zero-hook upstream `vLLM-Omni 0.30.0` (8× 1-GPU replicas, `q=0.15..1.10` RPS) |
| `bagel_40gb/sf_kvswap_lowqps/` | `b3b0b49` | **Canonical (Reused)** | `static_nccl_fission_kvswap` low-QPS points (`q=0.15, 0.20` RPS: `90.9%/78.2%`, 0 OOM) |
| `bagel_40gb/wave2_qps_sweep/` | `3cd8760` | **Canonical Ref** | Merged report `m23-suite-a-merged.json` & `WAVE2_MASTER_SUMMARY.md` for reusable `Mono-DP`, `Mono-KVSwap`, `SF+Swap`, and `Prism+Tetri (1-tok)` references |
| `bagel_35gib/e1d49e5_q080_guard_off/` | `e1d49e5` | **Canonical Ref** | Prior `e1d49e5` `Guard=OFF` 35 GiB `q=0.80` runs retained for cross-build reproducibility |
| `bagel_35gib/wave2_q040_q080_ref/` | `3cd8760` | **Canonical Ref** | Wave-2 35 GiB quota sweep (`q=0.40, 0.80`) retained for `Mono-DP` & `Prism (1-tok)` DNF reference |

### 2.3 `slo_scale/` (Canonical `0bf5c52` Primary + `ce8ce09` Archive)

- **[`slo_scale/bagel_40gb_q040_0bf5c52/`](./slo_scale/bagel_40gb_q040_0bf5c52/)** (**Primary**, `10/10 ok`, `gpu04`, `Guard=OFF`, fair FCFS `Prism-WT` + Fix A3): 5/5 clean sweep across `{(1.8,2.0), (2.0,2.5), (2.0,3.0), (2.5,3.5), (3.0,4.0)}`. Fix A3 slashes `(2.0,2.5)` `starvation_promotions` `79 -> 31` (`-61%`), flipping the prior inversion to **`+8.0 pp` Steady Turn / `+10.0 pp` Session**. Overall leads span **`+3.3 to +19.7 pp` Steady Turn**, **`+1.3 to +23.7 pp` Session**, and **`+8.8 to +27.0 pp` DiT Turn** across all 5 points.
- [`slo_scale/bagel_40gb_q040_ce8ce09/`](./slo_scale/bagel_40gb_q040_ce8ce09/) (`18/18 ok`, pre-Route-A 4-policy archive incl. `Mono-KVSwap` & `Static-Fis.+Swap`). See [`slo_scale/README.md`](./slo_scale/README.md).

### 2.4 `bursty_cv/` (Canonical `0bf5c52` Primary + `ce8ce09` Archive)

- **[`bursty_cv/bagel_40gb_q025_0bf5c52/`](./bursty_cv/bagel_40gb_q025_0bf5c52/)** (**Primary**, `8/8 ok`, `gpu04`, `Guard=OFF`, fair FCFS `Prism-WT` + Fix A3): Independent `Gamma(CV in {1.0, 2.0, 4.0, 6.0})` sweep at `q=0.25`. Crossfade maintains `AR TPOT P95 ≤ 100.0 ms < 101.4 ms` across all 4 CVs and monotonically widens its lead over FCFS `Prism-WT` from `CV=1.0` (`+3.0 pp` Steady Turn / `+3.9 pp` Sess / `+5.7 pp` DiT Turn) through `CV=2.0` (`+5.3 / +9.3 / +11.0 pp`) and `CV=4.0` (`+9.0 / +11.1 / +18.5 pp`) to `CV=6.0` (**`+14.9 pp` Steady Turn / `+14.6 pp` Sess / `+27.4 pp` DiT Turn / `3.26×` lower Active-JCT P95** `164.5 s vs 536.5 s`).
- [`bursty_cv/bagel_40gb_q025_ce8ce09/`](./bursty_cv/bagel_40gb_q025_ce8ce09/) (`16/16 ok`, pre-Route-A 4-policy archive incl. `Mono-KVSwap` & `Static-Fis.+Swap`). See [`bursty_cv/README.md`](./bursty_cv/README.md).

### 2.5 `ablation_study/` (Canonical `0bf5c52` Primary + `ce8ce09`/Reused — Zero `Guard=ON` Pending)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `bagel_35gib_q080_loo/0bf5c52_guard_off/` | **`0bf5c52`** | **Canonical Primary (Route A)** | Complete 5-arm `Guard=OFF` 35 GiB `q=0.80` LOO ablation paired with `rate_scale/bagel_35gib/0bf5c52_guard_off/q0p80/morphserve` (`192/192`, `0 OOM`, `48.9%` All-Turn / `45.2%` Steady Turn / `10.14 s` TTFT95 / `24.65 GiB` mirror): `no_m1_scoped_vae` drops to `39.1%` All-Turn (`-9.8 pp`) / `39.7%` Steady Turn (`-5.5 pp`, `6 OOM`, flipping the prior `ce8ce09` inversion!), `no_m1_tripool_vmm` (`45.1%` All / `43.0%` Steady, `23 OOM`), `no_m2_dual_path` (`44.9%` All / `41.6%` Steady `-3.6 pp`), `no_pacer_only` (`43.2%` All / `42.7%` Steady, `20.15 s` TTFT `2.0×`), `no_numa_only` (`46.5%` All `-2.4 pp` / `46.0%` Steady, `20.44 s` TTFT `2.0×`, `98.15 GiB` **`3.98×` mirror DRAM**) + provenance |
| `bagel_40gb_q040_loo_ce8ce09/` | `ce8ce09` | **Canonical Primary** | Same-node (`gpu04`) `Guard=OFF` `q=0.40` LOO ablations paired with `q0p40/morphserve`: `no_queue_sched` drops `-9.7 pp` Steady Turn (`52.9%` vs `62.6%`), `-8.8 pp` Sess, `-13.9 pp` DiT, `+38.7%` TTFT; `no_m2_dual_path` raises TPOT P95 to `101.1 ms` |
| `bagel_40gb_q040_loo/` | `e1d49e5` | **Canonical (Reused)** | Same-node `Guard=OFF` 7-arm LOO ablation at `q=0.40` (`full_morphserve`, `no_m4_preemption`, `no_ar_coalesce`, `no_cow_only`, `no_loopback_only`, `no_m2_dualpath`, `no_m1_tripool_vmm`) + provenance |
| `bagel_35gib_q080_loo/ce8ce09_guard_off/` | `ce8ce09` | **Pre-Route-A Archive** | Prior `ce8ce09` `Guard=OFF` 35 GiB `q=0.80` 5-arm LOO archive (pre-Fix-A2) retained for before/after comparison |
| `bagel_35gib_q080_loo/h1_tri2mib_35g_guard_off/` | `e1d49e5` | **Canonical (Reused)** | Uniform 2 MiB `Guard=OFF` 35 GiB run (`46.0%` Turn / `21.7%` Session, 0 OOM) + provenance |
| `bagel_35gib_q080_loo/bagel_35gib_vmm_vae_wave2/` | `3cd8760` | **Canonical Ref** | Wave-2 35 GiB `-VMM` & `-Scoped-VAE` ablations at `q=0.40, 0.80` |
| `bagel_40gb_q110_ref/` | `e1d49e5`, `3cd8760` | **Canonical Ref** | `Guard=OFF` `q=1.10` VMM ablation (`full_morphserve_q110` vs. `no_m1_tripool_vmm_q110`, 0 OOM) + Wave-2 `m23-ablations-q110-merged.json` (`Naive-Offload` host mirror DRAM reference) |
| `guard_off_evidence/` | `e1d49e5` | **Canonical (Reused)** | 2×2 DiT-SLO preemption guard ablation (`morphserve`, `no_dit_slo_guard`, `prism_tetriserve_whole_turn`, `prism_tetriserve_wt_guard`) proving why `Guard=OFF` is locked globally |

### 2.6 `other/` (Microbenchmarks, Dynamic Workloads, Cross-Arch, Multi-Node, Exactness)

| Subdirectory | Build / Era | Status | Contents & Verified Summary |
| --- | --- | --- | --- |
| `phase_shift_and_think/phase_shift_360s_q080_0bf5c52/` | **`0bf5c52`** | **Canonical Primary (Route A)** | Same-node (`gpu04`) `Guard=OFF` 360 s phase-shift at `q=0.80`: `Crossfade` (`288/288`, `0 OOM`, `40.4%` Steady Turn / `43.2%` All-Turn, `26.1%` Sess, `7.9%` DiT `1.65×`, `77.8%` AR `+14.8 pp`, `2.30 s` TTFT `1.52×`, `98.6 ms` TPOT, **`700.8 s` JCT P95**) vs. fair FCFS `Prism-WT` (`36.9%` Steady Turn / `39.8%` All-Turn, `23.4%` Sess, `4.8%` DiT, `63.0%` AR, `3.48 s` TTFT, **`2353.9 s` JCT P95 — `3.36×` slower**) + provenance |
| `phase_shift_and_think/phase_shift_360s_q080_ce8ce09/` | `ce8ce09` | **Pre-Route-A Archive** | Prior `ce8ce09` `Guard=OFF` 360 s phase-shift archive (`Prism-WT` shared `memory_slack` queue, 1 OOM + 9 err) |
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
