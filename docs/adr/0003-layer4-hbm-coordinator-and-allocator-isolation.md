---
status: accepted
---

# 0003 — Place `HbmBudgetCoordinator` in Layer 4 `vmm/` with Pool-Tag Allocator Isolation

We place `HbmBudgetCoordinator` and `GpuDeviceProbe` in Layer 4 (`python/morphserve/vmm/`) and isolate `TriPool-VMM` Arena-2 scopes (`"tripool_arena2"`) from `vLLM-Omni`'s `CuMemAllocator` (`"vllm_cumem"`) via a ref-counted `AllocatorScopeController`, rather than leaving headroom, `set_per_process_memory_fraction`, and `empty_cache()` calls scattered across Layer 3 adapters and Layer 4 VMM utilities.

## Considered Options

- **Layer 4 `vmm/budget_coordinator.py` (Chosen)**: Preserves the strict top-down DAG (`vmm/` never imports `models/`, `engine/`, or `worker/`), allows `tripool.py`, `pager.py`, and `kv_cache.py` to route all allocator mutations through one coordinator, and enforces `AllocatorScopeCollisionError` before nested cross-allocator scopes can corrupt CUDA VMM mappings.
- **Layer 3 `models/hbm_coordinator.py` (Rejected)**: Would leave 12 bare `empty_cache()` and `set_per_process_memory_fraction` calls stranded inside Layer 4 `vmm/` unable to call upward without violating the unidirectional DAG.

## Consequences

- `python/morphserve/vmm/` stays 100% model-agnostic (enforced by an AST firewall forbidding `vmm -> models/engine/worker` imports and by moving BAGEL/FLUX parameter/VAE heuristics into declarative `ParamFilterSpec` and `VaeScopePolicy` supplied by model loaders).
- Existing MorphServe numerical invariants (`35 GiB` BAGEL, `12 GiB` InternVL-U, `40 GB` `2,816 MiB` elastic floor, `b=2` VAE) stay verbatim (Tier 1 behavior-preserving), while cross-allocator guards activate only when an external `"vllm_cumem"` scope is active.
