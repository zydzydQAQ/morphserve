# Transitional Wave-D `Guard=ON` 35 GiB Ablation Reference (Pending `Guard=OFF` Rerun)

The four `BAGEL-7B-MoT` 35 GiB quota runs in this directory (`morphserve`, `no_m2_dualpath`, `no_pacer_only`, `no_numa_only`, build `e1d49e5`, `q = 0.80` RPS, migrated from `osdi27-waved-e1d49e5/b2b_bagel35g_q080/`) were collected under the earlier default `Guard=ON` setting before `Guard=OFF` was locked globally.

- **Retained temporarily** for Pillar-2 active-morphing routing/NUMA-mirror reference (`24.65 GiB` shared vs. `98.15 GiB` `-NUMA`) and backward compatibility with `generate_data_figures.py` Figures 8(c) and 9(c).
- **Status**: Pending clean `Guard=OFF` rerun matching `../h1_tri2mib_35g_guard_off/` and `../../../rate_scale/bagel_35gib/e1d49e5_q080_guard_off/morphserve_guard_off/`.
