# Crossfade Domain Glossary

- **CPTG (Co-Located Prefix-to-Generation)**: Unified multimodal architecture serving interleaved AR understanding and DiT generation within shared sessions.
  - **`tight_mot`** (e.g., BAGEL-7B-MoT): Mixture-of-Transformers where AR and DiT share deep multi-layer KV states (up to multi-GiB) and 28 generation-expert (`moe_gen`) slabs.
  - **`bridge_mllm_dit`** (e.g., InternVL-U): Decoupled MLLM + DiT linked by a compact conditioning bridge (~0.44 MiB).
- **Control Plane (`libcrossfade_control.so`)**: Pure C++17 online decision engine (`ClusterRouter`, `GpuWaitQueue`, `EdfScheduler`) with zero CUDA/OS/JSON dependencies.
- **Systems Runtime (`libcrossfade_runtime.so`)**: Pure C++17 GPU memory & transport engine (`TriPoolVMM`, `NumaMirror`, `H2dLock`, `PeerTransport`) with zero policy/JSON dependencies.
- **TriPool-VMM**: Single physical CUDA VMM pool partitioned dynamically into **Arena 1** (2 MiB demand-paged KV), **Arena 2** (Scoped-VAE transient `MemPool`), and **Arena 3** (64 MiB / 16 MiB generation-expert super-handles).
- **Dual-Path Routing**: Per-transition crossover selecting **Path A (`state_ship`)** over NCCL/SHM vs. **Path B (`in_place_morph`)** via pipelined Step-1 H2D expert loading.
- **Sub-Step Preemption (Algorithm 1)**: Adaptive `k`-layer chunked yielding inside DiT denoising loops driven by C++ `EdfScheduler` to preserve interactive AR TPOT SLOs.
- **LECP CoW (E1)**: Longest Exact Causal Prefix zero-copy Copy-on-Write KV sharing across 3-way CFG branches (`SharedPrefixCache`).
- **GPU Loopback (E2)**: In-HBM VAE decode -> `uint8` -> bit-exact Catmull-Rom PIL/TorchVision bicubic resize -> ViT/VAE re-encode eliminating CPU/PIL round-trips.
- **Batch-Invariant Decode (E3)**: Zero-split-K fixed-tile Triton GEMM, single-CTA RMSNorm, and per-row SDPA ensuring bit-identical decode across `B = 1..16`.
- **Late-Binding Work-Stealing**: Idle GPU callback stealing queued DiT waiters from congested peers when transfer + morph gain exceeds hysteresis (`300 ms`).
