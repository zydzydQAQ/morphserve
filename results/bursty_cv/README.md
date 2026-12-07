# Bursty Arrival CV Experiment Matrix (`bursty_cv/`)

This directory holds live synthetic bursty-arrival experiments measuring tail latency, Active-JCT, and steady-state SLO attainment under progressively heavier-tailed inter-arrival dispersion.

## Primary Canonical Matrix — Route A (`bagel_40gb_q025_0bf5c52/`)

| Parameter | Configuration |
| --- | --- |
| Build & Hardware | Immutable build **`0bf5c52`** (Route A: Fix A1 FCFS baselines + Fix A3 deadline-safe bypass guard), `BAGEL-7B-MoT`, same-node 8×A100-PCIE-40GB (`gpu04`) |
| Arrival Process | Independent synthetic `Gamma(CV)` (`--arrival-pattern gamma`, `--arrival-seed 2026`), bypassing 30 s block pacing & winsorization |
| Offered Load | `q = 0.25` RPS (`0.81× R₀`; `102` sessions for `CV ∈ {1.0, 2.0}`, `142` sessions for `CV ∈ {4.0, 6.0}`) |
| Preemption Guard | Globally locked `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) |
| Policies (Paired) | `morphserve` (`gpu_queue_mode=memory_slack`) vs. `prism_tetriserve_whole_turn` (`gpu_queue_mode=fcfs`) |
| Provenance | `bagel_40gb_q025_0bf5c52/provenance/{BUILD_INFO.json,runtime-facts.json,memory-summary.json,r3_slo_and_bursty_batch_summary.json}` (`8/8 ok`, `0 OOM`, `0 errors`, `0 stray PIDs`) |

### Verified `0bf5c52` Summary (`Steady Turn% / Session% / DiT Turn% / AR TPOT P95 / Active-JCT P95`)

| Target CV (`actual / steady CV`) | Crossfade (`morphserve`) | FCFS `Prism-WT` | Delta (`Turn / Sess / DiT Turn / JCT95`) |
| --- | --- | --- | --- |
| **`CV = 1.0`** (`1.02 / 1.09`) | **`85.7%`** / **`71.8%`** / **`79.1%`** / `83.9 ms` / **`114.1 s`** | `82.7%` / `67.9%` / `73.4%` / `54.8 ms` / `124.7 s` | **`+3.0 pp` / `+3.9 pp` / `+5.7 pp` / `-8.5%`** |
| **`CV = 2.0`** (`1.78 / 1.89`) | **`82.9%`** / **`65.3%`** / **`77.4%`** / `95.2 ms` / **`112.6 s`** | `77.6%` / `56.0%` / `66.4%` / `54.4 ms` / `124.6 s` | **`+5.3 pp` / `+9.3 pp` / `+11.0 pp` / `-9.6%`** |
| **`CV = 4.0`** (`3.32 / 3.08`) | **`69.0%`** / **`50.5%`** / **`55.9%`** / `96.5 ms` / **`185.5 s`** | `60.0%` / `39.4%` / `37.4%` / `55.5 ms` / `257.2 s` | **`+9.0 pp` / `+11.1 pp` / `+18.5 pp` / `1.39×` faster** |
| **`CV = 6.0`** (`4.25 / 3.77`) | **`75.4%`** / **`58.5%`** / **`68.5%`** / `100.0 ms` / **`164.5 s`** | `60.5%` / `43.9%` / `41.1%` / `56.0 ms` / `536.5 s` | **`+14.9 pp` / `+14.6 pp` / `+27.4 pp` / `3.26×` faster** |

**Key Takeaway**: Across all 4 burstiness levels (`CV = 1.0–6.0`), Crossfade maintains **`AR TPOT P95 ≤ 100.0 ms < 101.4 ms`** and monotonically widens its lead over FCFS `Prism-WT` from **`+3.0 pp` to `+14.9 pp` Steady Turn SLO**, **`+3.9 pp` to `+14.6 pp` Session SLO**, **`+5.7 pp` to `+27.4 pp` DiT Turn SLO**, and **`3.26×` lower Active-JCT P95** (`164.5 s` vs. `536.5 s`) at `CV = 6.0`.

---

## Pre-Route-A Reference Archive (`bagel_40gb_q025_ce8ce09/`)

Retained for secondary baselines (`Mono-KVSwap`, `Static-Fis.+Swap`) and before/after Route-A provenance (`16/16 ok`; note that baselines in `ce8ce09` inherited `gpu_queue_mode=memory_slack`).

| Target CV (`actual / steady CV`) | Crossfade (`ce8ce09`) | Prism-WT (`memory_slack` ref) | Mono-KVSwap | Static-Fis.+Swap |
| --- | --- | --- | --- | --- |
| **`CV = 1.0`** (`1.02 / 1.09`) | `78.1%` / `61.5%` / `70.5%` / `87.2 ms` / `136.6 s` | `83.1%` / `65.4%` / `73.4%` / `54.2 ms` / `129.0 s` | `79.3%` / `59.0%` / `82.7%` / `52.7 ms` / `114.4 s` | `65.4%` / `44.9%` / `45.3%` / `53.3 ms` / `248.4 s` |
| **`CV = 2.0`** (`1.78 / 1.89`) | `86.0%` / `68.0%` / `82.5%` / `97.2 ms` / `128.4 s` | `81.6%` / `61.3%` / `73.7%` / `53.4 ms` / `130.5 s` | `68.4%` / `42.7%` / `72.3%` / `52.8 ms` / `128.5 s` | `59.6%` / `34.7%` / `40.1%` / `55.4 ms` / `253.4 s` |
| **`CV = 4.0`** (`3.32 / 3.08`) | `71.0%` / `56.6%` / `58.1%` / `97.0 ms` / `180.8 s` | `60.3%` / `39.4%` / `38.0%` / `57.6 ms` / `219.7 s` | `48.3%` / `20.2%` / `53.6%` / `57.1 ms` / `259.7 s` | `39.0%` / `17.2%` / `13.4%` / `56.5 ms` / `401.2 s` |
| **`CV = 6.0`** (`4.25 / 3.77`) | `73.0%` / `48.8%` / `65.1%` / `99.8 ms` / `154.1 s` | `62.9%` / `47.6%` / `43.2%` / `59.0 ms` / `252.1 s` | `52.8%` / `34.1%` / `51.4%` / `55.8 ms` / `426.7 s` | `40.7%` / `15.9%` / `15.1%` / `60.0 ms` / `372.1 s` |
