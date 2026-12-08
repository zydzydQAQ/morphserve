---
status: accepted
---

# 0001 — Integrate with vLLM-Omni as a Unified Backend (Option A)

We integrate Crossfade with `vLLM-Omni` (`0.30.0`) as a unified execution backend sitting behind an online `CrossfadeServingEngine` seam while quarantining all `vllm_omni` model-loading and compatibility code into a single `ModelBackendAdapter` (`models/vllm_omni_quarantine.py`), rather than rewriting Crossfade as a multi-stage `OmniStage` plugin or native vLLM PagedAttention extension.

## Considered Options

- **Option A (Chosen)**: Keep Crossfade's C++17 `TriPool-VMM`, `DualPathMorphRouter`, `PeerByteTransport`, and single-process $k$-layer EDF preemption intact; expose a Protocol-typed `VllmOmniUnifiedBackend` above `CrossfadeServingEngine` and isolate all `vllm_omni` imports behind `ModelBackendAdapter`.
- **Option B (Rejected)**: Inject `TriPool-VMM` and `BagelExecutionInterceptor` into `vllm-omni`'s `bagel_single_stage` worker while rewriting `AsyncOmni`. Rejected because upstream `vllm-omni` internals churn rapidly and still require separate `InternVL-U` support.
- **Option C (Rejected)**: Rewrite onto vLLM V1 PagedAttention and static multi-stage `OmniStage` processes. Rejected because static per-stage GPU binding, `CuMemAllocator` pre-allocation, and inter-stage `/dev/shm` KV copies directly conflict with `TriPool-VMM`, `in_place_morph`, `LECP CoW`, and sub-step AR preemption.

## Consequences

- Layer 4 (`vmm/`) and Layer 3 (`kernels/`) stay 100% free of `vllm_omni` imports (enforced by an AST firewall test).
- `vllm-omni` version upgrades (e.g., upstream ViT `nhwpqc` / `post_layernorm` fixes or `AttentionMetadata` changes) touch only `models/vllm_omni_quarantine.py`.
- Offline CPU TDD runs the full C++17 CTest and Python pytest suite without installing `vllm_omni`.
