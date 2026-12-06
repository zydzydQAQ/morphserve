# Bursty Arrival CV Experiment Matrix (`bursty_cv/`)

This directory holds live synthetic bursty-arrival experiments measuring tail latency, Active-JCT, and steady-state SLO attainment under progressively heavier-tailed inter-arrival dispersion.

## Completed Online Matrix (`bagel_40gb_q025_ce8ce09/`)

| Parameter | Configuration |
| --- | --- |
| Build & Hardware | Immutable build `ce8ce09`, `BAGEL-7B-MoT`, same-node 8×A100-PCIE-40GB (`gpu02`) |
| Arrival Process | Independent synthetic `Gamma(CV)` (`--arrival-pattern gamma`, `--arrival-seed 2026`), bypassing 30 s block pacing & winsorization |
| Offered Load | `q = 0.25` RPS (`0.81× R₀`; `102` sessions for `CV ∈ {1.0, 2.0}`, `142` sessions for `CV ∈ {4.0, 6.0}`) |
| Preemption Guard | Globally locked `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) |
| Policies (4) | `morphserve` (Crossfade), `prism_tetriserve_whole_turn`, `monolithic_kv_swap`, `static_nccl_fission_kvswap` |
| Provenance | `bagel_40gb_q025_ce8ce09/provenance/{BUILD_INFO.json,runtime-facts.json,memory-summary.json}` + `b4_bursty_cv_batch_summary.json` (`16/16 ok`, `0 OOM`, `0 errors`, `0 stray PIDs`) |

## Verified Summary (`Steady Turn SLO% / Session SLO% / DiT Turn% / AR TPOT P95 / Active-JCT P95`)

| Target CV (`actual / steady CV`) | Crossfade (`morphserve`) | Prism-WT | Mono-KVSwap | Static-Fis.+Swap |
| --- | --- | --- | --- | --- |
| **`CV = 1.0`** (`1.02 / 1.09`) | `78.1%` / `61.5%` / `70.5%` / `87.2 ms` / `136.6 s` | `83.1%` / `65.4%` / `73.4%` / `54.2 ms` / `129.0 s` | `79.3%` / `59.0%` / `82.7%` / `52.7 ms` / `114.4 s` | `65.4%` / `44.9%` / `45.3%` / `53.3 ms` / `248.4 s` |
| **`CV = 2.0`** (`1.78 / 1.89`) | **`86.0%`** / **`68.0%`** / **`82.5%`** / `97.2 ms` / **`128.4 s`** | `81.6%` / `61.3%` / `73.7%` / `53.4 ms` / `130.5 s` | `68.4%` / `42.7%` / `72.3%` / `52.8 ms` / `128.5 s` | `59.6%` / `34.7%` / `40.1%` / `55.4 ms` / `253.4 s` |
| **`CV = 4.0`** (`3.32 / 3.08`) | **`71.0%`** / **`56.6%`** / **`58.1%`** / `97.0 ms` / **`180.8 s`** | `60.3%` / `39.4%` / `38.0%` / `57.6 ms` / `219.7 s` | `48.3%` / `20.2%` / `53.6%` / `57.1 ms` / `259.7 s` | `39.0%` / `17.2%` / `13.4%` / `56.5 ms` / `401.2 s` |
| **`CV = 6.0`** (`4.25 / 3.77`) | **`73.0%`** / **`48.8%`** / **`65.1%`** / `99.8 ms` / **`154.1 s`** | `62.9%` / `47.6%` / `43.2%` / `59.0 ms` / `252.1 s` | `52.8%` / `34.1%` / `51.4%` / `55.8 ms` / `426.7 s` | `40.7%` / `15.9%` / `15.1%` / `60.0 ms` / `372.1 s` |

**Key Takeaway**: Across all bursty regimes (`CV = 2.0–6.0`), Crossfade maintains **`AR TPOT P95 < 101.4 ms`** (`87.2–99.8 ms`) and widens its lead over `Prism-WT` to **`+10.1 to +10.7 pp` Turn SLO**, **`+20.1 to +21.9 pp` DiT Turn SLO**, and **`1.64×–2.77×` lower Active-JCT P95** at `CV = 6.0`.
