# SLO Scale Experiment Matrix (`slo_scale/`)

This directory holds online SLO-tightness scaling experiments evaluating how serving policies degrade or recover across progressively tighter and looser latency SLO multipliers under a fixed offered load.

## Planned Online Matrix (Tier-1 Pending)

| Parameter | Configuration |
| --- | --- |
| Model & Hardware | `BAGEL-7B-MoT`, 8×A100-PCIE-40GB (40 GB unthrottled) |
| Offered Load | `q = 0.40` RPS (stationary trace) |
| Preemption Guard | Globally locked `Guard=OFF` (`enable_dit_slo_preempt_guard=false`) |
| Core Policies (5) | `morphserve` (Crossfade), `prism_tetriserve_whole_turn`, `monolithic_kv_swap`, `static_nccl_fission_kvswap`, `monolithic_dp` (or upstream `vLLM-Omni` reference) |
| Synced `(k_ar, k_dit)` Grid | `(1.8, 2.0)`, `(2.0, 2.5)`, `(2.0, 3.0)*`, `(2.5, 3.5)`, `(3.0, 4.0)` |
| Default Anchor Reuse | `(2.0, 3.0)*` is reused directly from `../rate_scale/bagel_40gb/e1d49e5_guard_off/q040_3seed/` (zero redundant rerun) |

## Provenance Convention

Every completed run placed in this directory must preserve its immutable `BUILD_INFO.json` and `runtime-facts.json` alongside raw JSON reports (no `.log` or temporary files).
