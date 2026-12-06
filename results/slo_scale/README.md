# SLO Scale Experiment Matrix (`slo_scale/`)

This directory holds live online SLO-tightness scaling experiments evaluating how serving policies degrade or recover across progressively tighter and looser latency SLO multipliers under a fixed offered load (`q = 0.40` RPS, 1.29× saturation).

## Completed Online Matrix (`bagel_40gb_q040_ce8ce09/`)

| Parameter | Configuration |
| --- | --- |
| Build & Hardware | Immutable build `ce8ce09`, `BAGEL-7B-MoT`, same-node 8×A100-PCIE-40GB (`gpu04`) |
| Offered Load | `q = 0.40` RPS (`116` total / `80` steady sessions, `actual_arrival_cv = 0.925`) |
| Preemption Guard | Globally locked `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) |
| Policies (4 internal + anchor) | `morphserve` (Crossfade), `prism_tetriserve_whole_turn`, `monolithic_kv_swap`, `static_nccl_fission_kvswap` |
| Synced `(k_ar, k_dit)` Grid | `(1.8, 2.0)`, `(2.0, 2.5)`, `(2.0, 3.0)` (same-node paired anchor), `(2.5, 3.5)`, `(3.0, 4.0)` |
| Provenance | `bagel_40gb_q040_ce8ce09/provenance/{BUILD_INFO.json,runtime-facts.json,memory-summary.json}` + `b3_slo_scale_batch_summary.json` (`18/18 ok`, `0 stray PIDs`, `0 errors`) |

## Verified Summary (`Steady Turn SLO% / Session SLO% / DiT Turn% / AR TTFT P95 / AR TPOT P95`)

| `(k_ar, k_dit)` | Crossfade (`morphserve`) | Prism-WT | Mono-KVSwap | Static-Fis.+Swap |
| --- | --- | --- | --- | --- |
| **`(1.8, 2.0)`** (`TPOT≤91.3 ms`) | `47.5%` / **`26.3%`** / `24.1%` / **`2.07 s`** / `94.8 ms` | `49.6%` / `25.0%` / `22.6%` / `3.22 s` / `56.5 ms` | `31.5%` / `20.0%` / `29.9%` / `19.73 s` / `56.9 ms` | `42.9%` / `23.8%` / `10.2%` / `5.52 s` / `54.1 ms` |
| **`(2.0, 2.5)`** (`TPOT≤101.4 ms`) | `48.3%` / `27.5%` / `21.9%` / `2.59 s` / `103.0 ms` | `55.5%` / `38.8%` / `27.7%` / `2.25 s` / `55.9 ms` | `34.5%` / `17.5%` / `35.0%` / `20.80 s` / `56.6 ms` | `48.7%` / `27.5%` / `16.8%` / `4.86 s` / `54.9 ms` |
| **`(2.0, 3.0)`** (canonical) | **`63.9%`** / **`43.8%`** / **`41.6%`** / **`2.14 s`** / `89.5 ms` | `55.5%` / `35.0%` / `31.4%` / `2.20 s` / `58.6 ms` | *(reused `rate_scale` ref)* | *(reused `rate_scale` ref)* |
| **`(2.5, 3.5)`** (`TPOT≤126.8 ms`) | **`70.2%`** / **`43.8%`** / **`50.4%`** / **`2.54 s`** / `105.2 ms` | `60.1%` / `40.0%` / `37.2%` / `3.86 s` / `59.2 ms` | `47.1%` (`1 OOM`) / `25.0%` / `54.0%` / `24.58 s` / `55.2 ms` | `49.6%` / `28.8%` / `17.5%` / `5.79 s` / `55.1 ms` |
| **`(3.0, 4.0)`** (`TPOT≤152.1 ms`) | **`76.9%`** / **`56.3%`** / **`62.8%`** / `3.03 s` / `131.2 ms` | `69.3%` / `48.8%` / `50.4%` / `2.91 s` / `57.7 ms` | `52.5%` / `23.8%` / `56.2%` / `24.07 s` / `53.8 ms` | `50.0%` / `23.8%` / `19.7%` / `5.67 s` / `58.1 ms` |

**Note on `(2.0, 2.5)`**: Tightening `k_dit` from `3.0` to `2.5` elevates `queue_starvation_promotions_total` from `29` to `79`, creating a sharp boundary before Crossfade opens a `+7.6 to +10.1 pp` Turn SLO lead over `Prism-WT` across `(2.0, 3.0)` through `(3.0, 4.0)`.
