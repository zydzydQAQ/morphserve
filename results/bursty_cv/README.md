# Bursty Arrival CV Experiment Matrix (`bursty_cv/`)

This directory holds synthetic bursty-arrival experiments measuring tail latency, survival, and steady-state SLO attainment under heavy-tailed inter-arrival dispersion.

## Planned Online Matrix (Tier-1 Pending)

| Parameter | Configuration |
| --- | --- |
| Model & Hardware | `BAGEL-7B-MoT`, 8×A100-PCIE-40GB (40 GB unthrottled) |
| Arrival Process | Synthetic Gamma inter-arrival times with target `CV in {1.0, 2.0, 4.0, 6.0}` |
| Offered Load | `q = 0.25` RPS |
| Preemption Guard | Globally locked `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) |
| Core Policies (5) | `morphserve` (Crossfade), `prism_tetriserve_whole_turn`, `monolithic_kv_swap`, `static_nccl_fission_kvswap`, `monolithic_dp` (or upstream `vLLM-Omni` reference) |
| Trace Controls | Bypass 30 s block-pacing and inter-arrival winsorization so extreme burstiness is preserved |
| Required Telemetry | Record realized `actual_arrival_cv` in every report JSON alongside standard steady-state SLO, OOM, and tail-latency metrics |

## Provenance Convention

Every completed run placed in this directory must preserve its immutable `BUILD_INFO.json` and `runtime-facts.json` alongside raw JSON reports (no `.log` or temporary files).
