# SLO Scale Experiment Matrix (`slo_scale/`)

This directory holds live online SLO-tightness scaling experiments evaluating how serving policies degrade or recover across progressively tighter and looser latency SLO multipliers under a fixed offered load (`q = 0.40` RPS, 1.29× saturation).

## Primary Canonical Matrix — Route A (`bagel_40gb_q040_0bf5c52/`)

| Parameter | Configuration |
| --- | --- |
| Build & Hardware | Immutable build **`0bf5c52`** (Route A: Fix A1 FCFS baselines + Fix A3 deadline-safe bypass guard), `BAGEL-7B-MoT`, same-node 8×A100-PCIE-40GB (`gpu04`) |
| Offered Load | `q = 0.40` RPS (`116` total / `80` steady sessions, `actual_arrival_cv = 0.925`) |
| Preemption Guard | Globally locked `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) |
| Policies (Paired) | `morphserve` (`gpu_queue_mode=memory_slack`) vs. `prism_tetriserve_whole_turn` (`gpu_queue_mode=fcfs`) |
| Synced `(k_ar, k_dit)` Grid | `(1.8, 2.0)`, `(2.0, 2.5)`, `(2.0, 3.0)`, `(2.5, 3.5)`, `(3.0, 4.0)` |
| Provenance | `bagel_40gb_q040_0bf5c52/provenance/{BUILD_INFO.json,runtime-facts.json,memory-summary.json,r3_slo_and_bursty_batch_summary.json}` (`10/10 ok`, `0 OOM`, `0 stray PIDs`, `0 errors`) |

### Verified `0bf5c52` Summary (`Steady Turn% / Session% / DiT Turn% / AR TTFT P95 / AR TPOT P95`)

| `(k_ar, k_dit)` | Crossfade (`morphserve`) | FCFS `Prism-WT` | Delta (`Turn / Sess / DiT Turn`) | `sp` (`ce8ce09 -> 0bf5c52`) |
| --- | --- | --- | --- | --- |
| **`(1.8, 2.0)`** (`TPOT≤91.3 ms`) | **`46.2%`** / **`28.8%`** / **`23.4%`** / **`2.24 s`** / `102.9 ms` | `42.9%` / `27.5%` / `10.9%` / `3.44 s` / `59.5 ms` | **`+3.3 pp` / `+1.3 pp` / `+12.5 pp`** | `37 -> 24` |
| **`(2.0, 2.5)`** (`TPOT≤101.4 ms`) | **`58.4%`** / **`43.8%`** / **`33.6%`** / **`2.24 s`** / `100.9 ms` | `50.4%` / `33.8%` / `24.8%` / `3.40 s` / `56.9 ms` | **`+8.0 pp` / `+10.0 pp` / `+8.8 pp`** | **`79 -> 31`** (`-61%`) |
| **`(2.0, 3.0)`** (canonical) | **`63.0%`** / **`40.0%`** / **`46.0%`** / **`2.12 s`** / `107.2 ms` | `53.4%` / `35.0%` / `29.2%` / `3.68 s` / `56.3 ms` | **`+9.6 pp` / `+5.0 pp` / `+16.8 pp`** | `33 -> 36` |
| **`(2.5, 3.5)`** (`TPOT≤126.8 ms`) | **`75.2%`** / **`57.5%`** / **`59.1%`** / **`2.45 s`** / `106.9 ms` | `55.5%` / `33.8%` / `32.1%` / `4.01 s` / `57.4 ms` | **`+19.7 pp` / `+23.7 pp` / `+27.0 pp`** | `39 -> 31` |
| **`(3.0, 4.0)`** (`TPOT≤152.1 ms`) | **`74.8%`** / **`57.5%`** / **`58.4%`** / **`2.78 s`** / `131.3 ms` | `61.8%` / `43.8%` / `37.2%` / `3.63 s` / `55.1 ms` | **`+13.0 pp` / `+13.7 pp` / `+21.2 pp`** | `28 -> 30` |

**Key Takeaway**: Fix A3 (`bypass_kills_shorter_feasible` guard) cuts `(2.0, 2.5)` `queue_starvation_promotions_total` from `79` to `31` (`-61%`), flipping the prior `-7.2 pp` Steady Turn / `-11.3 pp` Session inversion into a **`+8.0 pp` Steady Turn / `+10.0 pp` Session** win. Combined with Fix A1 (authentic FCFS baseline queues), Crossfade sweeps **5/5** SLO points on Steady Turn (`+3.3 to +19.7 pp`), Session (`+1.3 to +23.7 pp`), DiT Turn (`+8.8 to +27.0 pp`), and AR TTFT P95 (`1.31×–1.73×` faster).

---

## Pre-Route-A Reference Archive (`bagel_40gb_q040_ce8ce09/`)

Retained for secondary baselines (`Mono-KVSwap`, `Static-Fis.+Swap`) and before/after Route-A provenance (`18/18 ok`; note that baselines in `ce8ce09` inherited `gpu_queue_mode=memory_slack`).

| `(k_ar, k_dit)` | Crossfade (`ce8ce09`) | Prism-WT (`memory_slack` ref) | Mono-KVSwap | Static-Fis.+Swap |
| --- | --- | --- | --- | --- |
| **`(1.8, 2.0)`** (`TPOT≤91.3 ms`) | `47.5%` / `26.3%` / `24.1%` / `2.07 s` / `94.8 ms` | `49.6%` / `25.0%` / `22.6%` / `3.22 s` / `56.5 ms` | `31.5%` / `20.0%` / `29.9%` / `19.73 s` / `56.9 ms` | `42.9%` / `23.8%` / `10.2%` / `5.52 s` / `54.1 ms` |
| **`(2.0, 2.5)`** (`TPOT≤101.4 ms`) | `48.3%` / `27.5%` / `21.9%` / `2.59 s` / `103.0 ms` | `55.5%` / `38.8%` / `27.7%` / `2.25 s` / `55.9 ms` | `34.5%` / `17.5%` / `35.0%` / `20.80 s` / `56.6 ms` | `48.7%` / `27.5%` / `16.8%` / `4.86 s` / `54.9 ms` |
| **`(2.0, 3.0)`** (canonical) | `63.9%` / `43.8%` / `41.6%` / `2.14 s` / `89.5 ms` | `55.5%` / `35.0%` / `31.4%` / `2.20 s` / `58.6 ms` | *(reused `rate_scale` ref)* | *(reused `rate_scale` ref)* |
| **`(2.5, 3.5)`** (`TPOT≤126.8 ms`) | `70.2%` / `43.8%` / `50.4%` / `2.54 s` / `105.2 ms` | `60.1%` / `40.0%` / `37.2%` / `3.86 s` / `59.2 ms` | `47.1%` (`1 OOM`) / `25.0%` / `54.0%` / `24.58 s` / `55.2 ms` | `49.6%` / `28.8%` / `17.5%` / `5.79 s` / `55.1 ms` |
| **`(3.0, 4.0)`** (`TPOT≤152.1 ms`) | `76.9%` / `56.3%` / `62.8%` / `3.03 s` / `131.2 ms` | `69.3%` / `48.8%` / `50.4%` / `2.91 s` / `57.7 ms` | `52.5%` / `23.8%` / `56.2%` / `24.07 s` / `53.8 ms` | `50.0%` / `23.8%` / `19.7%` / `5.67 s` / `58.1 ms` |
