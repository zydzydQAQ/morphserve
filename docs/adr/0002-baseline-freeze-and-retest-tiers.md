---
status: accepted
---

# 0002 — Freeze OSDI '27 Baselines and Gate MorphServe Retests by Tier

We freeze both published OSDI '27 evaluation snapshots (`baseline-route-a-0bf5c52` at `78f0975` and `baseline-osdi27-final` at `513e43d` on `freeze/osdi27-baselines`) with a SHA-256 lock manifest (`results/BASELINE_LOCK.sha256.json`) and immutable C++ `PolicyConfig` / `WorkerBudgetPlanner` contract tests, keeping `bench/run_vllm_omni_baseline_8gpu.py` and all baseline presets strictly isolated from Option A refactoring.

## Consequences

- **Baselines never require GPU re-runs** during Option A refactoring as long as `test_baseline_freeze_contract.py` stays green.
- **MorphServe GPU retest requirements follow three strict tiers**:
  - **Tier 0 (Zero GPU retest)**: Additive outer seams, dead pass-through removal, freeze locks, and test-only changes; gated by CTest 4/4 + full pytest + lock contract.
  - **Tier 1 (Conditional 1×A100 gate + 4-cell 8×A100 MorphServe canary)**: Structural refactors touching `bagel_adapter`, `kv_cache`, `bagel_interceptor`, or `worker_runtime` because eager AR TPOT has only `2.8–6.9 ms` margin (`94.5–98.6 ms` vs `101.4 ms` SLO) and wrapper frames can extend `3.5–7.0 GiB` VAE/KV tensor lifetimes.
  - **Tier 2 (Mandatory subsystem retest)**: Any semantic change to scheduling/preemption, VMM eviction/carving, NUMA/NCCL transport, or kernel math; re-runs only MorphServe and affected LOO arms in the touched subsystem.
