# OSDI '27 Faithful Re-Evaluation Results Summary (2026-12-09)

Real-hardware evaluation on the Kairos `8xA100-PCIE-40GB` (and `2x8 = 16xA100`) cluster comparing **Crossfade v2** (three-plane architecture) against strictly isolated, upstream/paper-faithful baselines under `baselines/` (AST-verified zero Crossfade optimization leakage via `tests/python/test_baseline_isolation.py`).

- **Total Verified Real-Hardware Runs Archived**: **118**
- **Cluster Hardware**: PCIe Gen4 `NVIDIA A100-PCIE-40GB` (8 GPUs/node, 2 NUMA sockets/node, 10GbE inter-node Ethernet)
- **Container Image**: `192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2` (upstream `vllm-omni 0.30.0`, vendored `ovg-project/kvcached`, vendored `DiT-Serving/TetriServe`)
- **Locked Remote Archive**: `/data/share/jjjkairos/output/MORPHSERVE/osdi27-faithful-9e277cc/`
- **Local Repository Snapshot**: `results/osdi27-faithful-20261209/`

---

## 1. Campaign Status Overview

| Suite | Experiment | Hardware / Regime | Completed | Status |
| --- | --- | --- | :---: | --- |
| **M1** | BAGEL-7B-MoT 40 GB Rate Sweep (7 systems) | 8xA100 40 GB, `main_mix_v2_80` (240s/60s/150s) | **38/38** | Complete |
| **M2** | BAGEL-7B-MoT 35 GiB Constrained Quota (5 systems) | 8xA100 <= 35.00 GiB NVML | **20/20** | Complete |
| **M3** | Static-Fission Splits (`2U:6G`, `4U:4G`, `6U:2G`) | 8xA100 40 GB, `0.25-0.80 QPS` | **12/12** | Complete |
| **M4** | Dynamic Phase-Shift (`phase_shift_360s`, 6 systems) | 8xA100 40 GB, 360s 3-phase trace | **6/6** | Complete (2 extra splits queued in Wave 2) |
| **M6a** | InternVL-U 40 GB (`0.80, 1.60 QPS` + `-Dual-Path`) | 8xA100 40 GB, 48 sessions | **13/13** | Complete |
| **M6b** | InternVL-U 12 GiB Constrained Quota (7 systems) | 8xA100 <= 12.00 GiB NVML | **14/14** | Complete |
| **M5** | 2x8 = 16-GPU Multi-Node Scaling | 2x8xA100 10GbE (`0.80, 1.60 QPS`) | **1/10** | Paused (freed GPUs; `crossfade 0.80` landed) |
| **W2-C2a** | 40 GB 9-arm LOO Ablation + `Naive-Offload` DRAM | 8xA100 40 GB, `q=0.40` | **10/10** | Complete |
| **W2-C5** | Exactness (`accuracy_geneval_mmvet`, `Crossfade` vs `Mono-DP`) | 8xA100 40 GB, 96 sessions | **2/2** | Complete |
| **W2-C1** | `Mono-DP` 40 GB Reference (`0.15, 0.25 QPS`) | 8xA100 40 GB | **2/4** | Partial (`0.40, 0.60` pending) |
| **W2-Rem** | 35 GiB LOO (6), C3 SLO (9), C4 Gamma (9), S1 Think (12), S4 Skew (6), M4 2U/6U (2) | 8xA100 | **0/44** | Paused (ready to resume via `--skip-existing`) |

---

## 2. M1: BAGEL-7B-MoT 40 GB Main Rate Sweep (8xA100, `main_mix_v2_80`)

### Joint SLO Attainment (%) Across Offered QPS

| System | 0.15 QPS | 0.25 QPS | 0.40 QPS | 0.60 QPS | 0.80 QPS | 1.00 QPS | AR TPOT P95 Range | OOM / ERR (Total) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (Full)** | **80.0%** | **65.0%** | **17.7%** | **11.1%** | **7.3%** | **10.4%** | 62.1 - 102.8 ms | 0 / 0 |
| Mono-KVSwap | 72.5% | 51.7% | 8.3% | 6.2% | 2.6% | 1.2% | 66.3 - 74.3 ms | 0 / 0 |
| Prism (kvcached + KVPR) | 67.5% | 40.0% | 6.2% | 3.5% | 3.6% | 2.1% | 65.8 - 76.1 ms | 0 / 0 |
| TetriServe (Global DP) | 67.5% | 33.3% | 10.4% | 7.6% | 3.6% | 2.5% | 65.2 - 67.6 ms | 86 / 0 |
| vLLM-Omni (1-stage) | 55.0% | 41.7% | 7.3% | 9.0% | 6.8% | 5.8% | 139.5 - 1077.2 ms | 0 / 0 |
| Static-Fission+Swap (4U:4G) | 40.0% | 16.7% | 7.3% | 2.8% | 2.6% | 1.7% | 66.2 - 70.0 ms | 0 / 0 |
| vLLM-Omni (2-stage SHM, `bagel.yaml`) | 12.5% | - | 9.4% | - | - | - | 13.1 - 14.3 ms | 0 / 109 |

### M1 Detailed Latency Snapshot at `0.40 QPS` (96 sessions)

| System | Joint SLO | AR SLO | DiT SLO | AR TTFT P50 / P95 | AR TPOT P95 | DiT P50 | OOM / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (Full)** | 17.7% | 47.9% | 44.8% | 917.3 ms / 1.91 s | 102.8 ms | 23.27 s | 0 / 0 |
| Mono-KVSwap | 8.3% | 34.4% | 43.8% | 23.14 s / 57.04 s | 67.8 ms | 30.34 s | 0 / 0 |
| Prism (kvcached + KVPR) | 6.2% | 33.3% | 43.8% | 16.06 s / 57.28 s | 65.8 ms | 26.76 s | 0 / 0 |
| TetriServe (Global DP) | 10.4% | 44.8% | 34.4% | 4.03 s / 19.39 s | 66.6 ms | 62.30 s | 1 / 0 |
| vLLM-Omni (1-stage) | 7.3% | 33.3% | 44.8% | 368.8 ms / 3.69 s | 905.2 ms | 32.81 s | 0 / 0 |
| Static-Fission+Swap (4U:4G) | 7.3% | 43.8% | 30.2% | 7.96 s / 113.66 s | 67.0 ms | 80.33 s | 0 / 0 |
| vLLM-Omni (2-stage SHM, `bagel.yaml`) | 9.4% | 16.7% | 9.4% | 41.8 ms / 33.27 s | 13.1 ms | 39.43 s | 0 / 77 |

- **M1 Takeaways**: Crossfade wins **every single QPS point (0.15 to 1.00 QPS)** with **0 OOM / 0 ERR**, holding AR TPOT P95 within `62.1-102.8 ms` (well below the `202.8 ms` SLO), whereas `vLLM-Omni (1-stage)` degrades AR TPOT P95 to `139.5-1,077.2 ms`, `TetriServe` suffers `86` cumulative OOM crashes at `0.40-1.00 QPS`, and `vLLM-Omni (2-stage)` fails multi-image prompts with upstream's hard 1-image-per-prompt limitation (`err=32 / 77` at `0.15 / 0.40 QPS`).

---

## 3. M2: BAGEL-7B-MoT 35 GiB Constrained Quota (8xA100)

All 16 baseline runs stayed strictly within `35.00 GiB` physical NVML (`33.59-34.79 GiB`).
**Audit note (honest disclosure)**: Crossfade's 4 M2 runs (`c0237be`) configured `super=12544 + fine=1408 + pt_cap=20480 + reserve=1408 = 35840 MiB`, but measured `peak_nvml_used_mib = 38.28-38.36 GiB` (above `35.00 GiB` due to CUDA/NCCL + pre-rebind peak / Arena-2 accounting); tighten `pt_cap`/`super_pool` and re-verify `<= 35.00 GiB` physical NVML when resuming Wave 2.

| System | 0.15 QPS (OOM / Rej) | 0.25 QPS (OOM / Rej) | 0.40 QPS (OOM / Rej) | 0.60 QPS (OOM / Rej) | Peak NVML |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (TriPool-VMM)** | **77.5%** (0 OOM) | **61.7%** (0 OOM) | **18.8%** (1 OOM) | **9.0%** (3 OOM) | 38.36 GiB |
| Mono-KVSwap | 65.0% (3 OOM) | 63.3% (6 OOM) | 9.4% (9 OOM) | 4.2% (14 OOM) | 34.79 GiB |
| Prism (kvcached + KVPR) | 45.0% (14 OOM) | 51.7% (20 OOM) | 15.6% (32 OOM) | 4.9% (48 OOM) | 33.59 GiB |
| Naive-Offload | 62.5% (3 OOM) | 33.3% (5 OOM) | 6.2% (26 OOM) | 2.8% (54 OOM) | 34.77 GiB |
| Graceful-Adm | 65.0% (5 OOM) | 63.3% (6 OOM) | 32.3% (11 OOM, 14 rej) | 17.4% (13 OOM, 43 rej) | 34.77 GiB |

- **M2 Takeaways**: Under the 35 GiB HBM cap, `Prism` suffers **14/20/32/48 OOM crashes (33%-35% crash rate)**, `Naive-Offload` suffers **54 OOM (37.5%)** at `0.60 QPS`, `Mono-KVSwap` suffers **14 OOM**, and `Graceful-Adm` drops **39% of arrivals (13 OOM + 43 rejected)** at `0.60 QPS`. Crossfade achieved **97.9%-100% survival (0/0/1/3 OOM)** and **77.5% / 61.7% / 18.8% / 9.0%** Joint SLO, but needs a `<= 35.00 GiB` NVML tightening pass (currently `38.36 GiB` peak NVML) before camera-ready.

---

## 4. M3: Static-Fission Split Sweep (8xA100 40 GB, All 0 OOM / 0 ERR)

| Split Policy | 0.25 QPS | 0.40 QPS | 0.60 QPS | 0.80 QPS | TTFT P50 Range | DiT P50 Range |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Static 2U:6G + Swap | 18.3% | 10.4% | 2.8% | 3.6% | 19.37 s - 210.60 s | 24.66 s - 98.40 s |
| Static 4U:4G + Swap | 15.0% | 7.3% | 2.8% | 2.1% | 2.75 s - 23.25 s | 40.09 s - 188.41 s |
| Static 6U:2G + Swap | 18.3% | 16.7% | 8.3% | 4.2% | 878.4 ms - 6.78 s | 116.54 s - 505.07 s |
| *Reference: Crossfade (M1)* | **65.0%** | **17.7%** | **11.1%** | **7.3%** | 0.90 s - 1.38 s | 10.6 s - 115.6 s |

---

## 5. M4: Dynamic Phase-Shift (`phase_shift_360s`, 8xA100 40 GB)

| System | Joint SLO | AR SLO | DiT SLO | AR TTFT P50 / P95 | AR TPOT P95 | DiT P50 | OOM / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (Full)** | 14.2% | 53.5% | 37.1% | 931.5 ms / 7.42 s | 93.2 ms | 103.20 s | 0 / 0 |
| vLLM-Omni (1-stage) | 4.9% | 35.4% | 43.8% | 329.6 ms / 2.98 s | 884.4 ms | 38.10 s | 0 / 0 |
| Mono-KVSwap | 4.2% | 36.8% | 36.5% | 60.81 s / 230.86 s | 67.4 ms | 141.13 s | 0 / 0 |
| TetriServe (Global DP) | 3.5% | 28.1% | 33.7% | 5.75 s / 22.94 s | 66.5 ms | 226.89 s | 45 / 0 |
| Prism (kvcached + KVPR) | 2.4% | 35.8% | 36.8% | 50.34 s / 225.60 s | 71.5 ms | 144.25 s | 0 / 0 |
| Static-Fission+Swap (4U:4G) | 1.7% | 34.7% | 33.3% | 48.91 s / 343.86 s | 66.7 ms | 246.37 s | 0 / 0 |

- **M4 Takeaways**: Under 3-phase modality skew shifts, Crossfade achieves **14.2% Joint SLO (0 OOM)** — outperforming `vLLM-Omni` by **2.9x** (9.5x worse AR TPOT P95 = `884.4 ms`), `Mono-KVSwap` by **3.4x**, `TetriServe` by **4.1x** (`45 OOM` crashes), `Prism` by **5.9x**, and `Static-Fission+Swap (4U:4G)` by **8.4x**.

---

## 6. M6a & M6b: InternVL-U Cross-Architecture Validation (8xA100, 48 Sessions)

### M6a: InternVL-U 40 GB

| System | 0.80 QPS Joint SLO | 0.80 TTFT P50 / P95 | 0.80 DiT P50 | 1.60 QPS Joint SLO | 1.60 TTFT P50 / P95 | 1.60 DiT P50 | OOM / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (Full)** | **58.3%** | 98.5 ms / 2.50 s | 4.42 s | **25.0%** | 133.3 ms / 5.60 s | 9.05 s | 1 / 0 |
| Crossfade (`-Dual-Path`) | - | - | - | 22.9% | 115.8 ms / 7.87 s | 8.75 s | 0 / 0 |
| TetriServe | 54.2% | 102.5 ms / 1.65 s | 4.85 s | 2.1% | 256.6 ms / 2.37 s | 11.60 s | 0 / 0 |
| Mono-KVSwap | 43.8% | 656.4 ms / 4.99 s | 3.83 s | 10.4% | 2.61 s / 14.49 s | 7.31 s | 0 / 0 |
| Prism (kvcached + KVPR) | 35.4% | 435.0 ms / 4.25 s | 3.83 s | 6.2% | 3.18 s / 10.01 s | 7.14 s | 0 / 0 |
| Naive-Offload | 31.2% | 1.35 s / 9.57 s | 4.48 s | 2.1% | 4.02 s / 19.17 s | 9.17 s | 0 / 0 |
| Static-Fission+Swap | 16.7% | 1.21 s / 22.44 s | 8.05 s | 2.1% | 5.45 s / 34.92 s | 12.20 s | 0 / 0 |

### M6b: InternVL-U 12 GiB Constrained Quota (All 14 Runs Strictly <= 12.00 GiB NVML)

| System (QPS) | Joint SLO | Survival | TTFT P50 / P95 | TPOT P95 | DiT P50 | Peak NVML | OOM / Rej / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (TriPool-VMM)** (`q=0.80`) | 35.4% | 100.0% | 473.1 ms / 5.21 s | 46.9 ms | 5.18 s | 11.44 GiB | 0 / 0 / 0 |
| Static-Fission+Swap (`q=0.80`) | 12.5% | 100.0% | 926.5 ms / 31.16 s | 46.1 ms | 10.67 s | 10.78 GiB | 0 / 0 / 0 |
| Naive-Offload (`q=0.80`) | 0.0% | 100.0% | 8.02 s / 24.23 s | 47.2 ms | 12.28 s | 10.90 GiB | 0 / 0 / 0 |
| Prism (`q=0.80`) | 43.8% | 83.3% | 97.2 ms / 3.05 s | 45.0 ms | 2.50 s | 11.49 GiB | 8 / 0 / 0 |
| Mono-KVSwap (`q=0.80`) | 52.1% | 83.3% | 90.2 ms / 2.57 s | 46.6 ms | 2.36 s | 11.76 GiB | 8 / 0 / 0 |
| TetriServe (`q=0.80`) | 45.8% | 83.3% | 96.5 ms / 1.64 s | 45.4 ms | 4.19 s | 11.72 GiB | 8 / 0 / 0 |
| Graceful-Adm (`q=0.80`) | 22.9% | 31.2% | 85.6 ms / 1.63 s | 45.6 ms | 2.29 s | 11.68 GiB | 4 / 29 / 29 |
| **Crossfade (TriPool-VMM)** (`q=1.60`) | 6.2% | 100.0% | 2.46 s / 15.46 s | 47.7 ms | 7.30 s | 11.44 GiB | 0 / 0 / 0 |
| Static-Fission+Swap (`q=1.60`) | 2.1% | 100.0% | 5.09 s / 24.74 s | 44.6 ms | 10.19 s | 10.78 GiB | 0 / 0 / 0 |
| Naive-Offload (`q=1.60`) | 0.0% | 100.0% | 15.50 s / 29.29 s | 47.2 ms | 16.00 s | 10.89 GiB | 0 / 0 / 0 |
| Prism (`q=1.60`) | 4.2% | 83.3% | 1.65 s / 6.48 s | 45.9 ms | 4.49 s | 11.51 GiB | 8 / 0 / 0 |
| Mono-KVSwap (`q=1.60`) | 4.2% | 83.3% | 1.68 s / 6.26 s | 46.1 ms | 4.61 s | 11.74 GiB | 8 / 0 / 0 |
| TetriServe (`q=1.60`) | 8.3% | 83.3% | 199.8 ms / 2.36 s | 45.0 ms | 11.52 s | 11.76 GiB | 8 / 0 / 0 |
| Graceful-Adm (`q=1.60`) | 27.1% | 37.5% | 88.5 ms / 1.63 s | 46.0 ms | 2.48 s | 11.72 GiB | 3 / 27 / 27 |

- **M6 Takeaways**: On 40 GB InternVL-U, Crossfade beats all 5 baselines at both `0.80` (**58.3%**) and `1.60 QPS` (**25.0%**, 2.4x over best baseline `Mono-KVSwap`, 4.0x over `Prism`, 12x over `TetriServe`/`Static-Fission`) and reduces TTFT P95 by `2.27 s` vs `-Dual-Path`. Under the strict 12 GiB quota (`<= 12.00 GiB` NVML), Crossfade is the **top 100%-survival (0 OOM) system** (**35.4% / 6.2%** vs `Static-Fission+Swap` **12.5% / 2.1%** and `Naive-Offload` **0.0% / 0.0%**), whereas `Prism`/`Mono-KVSwap`/`TetriServe` crash 100% of `1024^2` sessions (`8/48 = 16.7%` OOM) and `Graceful-Adm` rejects `56%-60%` of arrivals (`31%-37.5%` survival).

---

## 7. Wave 2 Completed Suites (40 GB LOO Ablation, C5 Exactness, C1 Mono-DP, M5 Partial)

### W2-C2a: BAGEL 40 GB `q=0.40` Leave-One-Out (LOO) Ablation & Host DRAM (`Naive-Offload`)

| Arm (`q=0.40`, 96 sessions) | Joint SLO | AR SLO | DiT SLO | AR TTFT P50 / P95 | AR TPOT P95 | DiT P50 | Host DRAM | OOM / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (Full, M1 ref)** | 17.7% | 47.9% | 44.8% | 917.3 ms / 1.91 s | 102.8 ms | 23.27 s | 0.21 GiB shm | 0 / 0 |
| `-Substep-Preempt` | 7.3% | 34.4% | 40.6% | 5.16 s / 22.86 s | 57.9 ms | 26.53 s | 0.21 GiB shm | 0 / 0 |
| `Step-Preempt-Only` | 12.5% | 35.4% | 49.0% | 1.14 s / 2.78 s | 1235.1 ms | 23.26 s | 0.21 GiB shm | 0 / 0 |
| `-CoW-CFG` | 24.0% | 53.1% | 47.9% | 792.3 ms / 1.81 s | 109.5 ms | 18.48 s | 0.21 GiB shm | 12 / 0 |
| `-Dual-Path` | 18.8% | 50.0% | 45.8% | 1.04 s / 13.99 s | 91.1 ms | 21.14 s | 0.21 GiB shm | 0 / 0 |
| `-Queue-Sched` | 20.8% | 54.2% | 45.8% | 913.6 ms / 5.96 s | 96.2 ms | 27.53 s | 0.21 GiB shm | 0 / 0 |
| `-Work-Stealing` | 21.9% | 51.0% | 47.9% | 923.2 ms / 3.46 s | 102.6 ms | 26.13 s | 0.21 GiB shm | 0 / 0 |
| `-Loopback` | 19.8% | 56.2% | 40.6% | 964.6 ms / 2.08 s | 98.3 ms | 28.04 s | 0.21 GiB shm | 0 / 0 |
| `-Pacer+NUMA` | 20.8% | 53.1% | 44.8% | 916.9 ms / 1.67 s | 103.2 ms | 25.75 s | 0.21 GiB shm | 0 / 0 |
| `KV-Recompute` | 28.1% | 55.2% | 52.1% | 901.0 ms / 1.76 s | 98.6 ms | 24.59 s | 0.21 GiB shm | 0 / 0 |
| **Naive-Offload (Standalone Baseline)** | 5.2% | 32.3% | 33.3% | 45.16 s / 91.81 s | 67.5 ms | 46.97 s | 85.0 GiB | 1 / 0 |

### W2-C5 Exactness (`accuracy_geneval_mmvet`, 96 sessions) & W2-C1 `Mono-DP` Reference

| Suite / System | Joint SLO | AR SLO | DiT SLO | AR TTFT P50 / P95 | AR TPOT P95 | DiT P50 | OOM / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C5 Exactness: **Crossfade** | 6.2% | 50.0% | 56.2% | 3.21 s / 5.21 s | 149.7 ms | 27.42 s | 0 / 0 |
| C5 Exactness: `Mono-DP` | 16.7% | 50.0% | 66.7% | 44.89 s / 64.55 s | 66.0 ms | 20.23 s | 0 / 0 |
| C1 `Mono-DP` (`q=0.15`) | 72.5% | 75.0% | 95.0% | 891.8 ms / 17.50 s | 68.2 ms | 8.73 s | 0 / 0 |
| C1 `Mono-DP` (`q=0.25`) | 58.3% | 73.3% | 81.7% | 903.5 ms / 6.65 s | 66.4 ms | 11.72 s | 0 / 0 |

### M5 Partial: 2x8 (16-GPU) Multi-Node Scaling (Paused to Free Cluster GPUs)

| System (16xA100, `q=0.80`) | Joint SLO | AR SLO | DiT SLO | AR TTFT P50 / P95 | AR TPOT P95 | DiT P50 | OOM / ERR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crossfade (2x8 = 16 GPU)** | 18.2% | 51.0% | 42.2% | 916.5 ms / 1.78 s | 101.3 ms | 25.44 s | 0 / 0 |

---

## 8. Paused / Remaining Experiments (Resume with `--skip-existing` on Build `69e5915`)

All remaining specs are pre-staged on build `69e5915` (already compiled on Kairos at `/data/share/jjjkairos/code/MORPHSERVE/builds/69e5915`):

1. **M5 (`2x8 = 16 GPU`, 9 runs remaining)**: `Crossfade` (`1.60 QPS`) + `Prism`, `TetriServe`, `Mono-KVSwap`, `Static-Fission+Swap` (`0.80, 1.60 QPS`).
2. **M2 Crossfade NVML Re-Verify (4 runs)**: Tighten BAGEL 35 GiB `pt_cap`/`super_pool` so `peak_nvml_used_mib <= 35.00 GiB` (baselines already verified `33.59-34.79 GiB`).
3. **W2-M4 Extra Splits (2 runs)**: `static_2u6g_kvswap`, `static_6u2g_kvswap` on `phase_shift_360s.json`.
3. **W2-C1 `Mono-DP` High QPS (2 runs)**: `0.40, 0.60 QPS`.
4. **W2-C2b 35 GiB Quota LOO (6 runs)**: `uniform_2mib`, `no_scoped_vae`, `no_vmm`, `no_dual_path`, `no_pacer_only`, `no_numa_only` at `q=0.25`, `quota=35.0 GiB`.
5. **W2-C3 SLO Scale (9 runs)**: `(ar_k, dit_k)` in `(1.5, 2.0)`, `(2.5, 3.5)`, `(3.0, 4.0)` across `Crossfade`, `Prism`, `TetriServe` at `q=0.40`.
6. **W2-C4 Bursty Gamma (9 runs)**: `CV` in `{0.5, 2.0, 4.0}` across `Crossfade`, `Prism`, `TetriServe` at `q=0.40`.
7. **W2-S1 Think-Time Sensitivity (12 runs)**: `0s, 15s, 30s` across `Crossfade`, `KV-Recompute`, `Prism`, `Mono-KVSwap` at `q=0.40`.
8. **W2-S4 AR/DiT Skew (6 runs)**: `skew_ar20_dit80`, `skew_ar50_dit50`, `skew_ar80_dit20` across `Crossfade` vs `Static-Fission+Swap` at `q=0.40`.
