# Crossfade

Crossfade (implemented under package `morphserve`) is an exact, paradigm-aware serving system for interleaved autoregressive and diffusion multimodal models across multi-GPU clusters.

## Language

### Workload & Model Paradigms

**CPTG** (Cross-Paradigm Transition Graph):
The multi-turn execution graph of a single multimodal session alternating between autoregressive (`AR`) understanding/reasoning turns and diffusion (`DiT`) generation/editing turns.
_Avoid_: multimodal pipeline, request DAG

**`tight_mot`**:
A unified Mixture-of-Transformers model paradigm (`BAGEL-7B-MoT`) where understanding and generation share full multi-turn KV history across branches (`main`, `cfg_text`, `cfg_img`).
_Avoid_: monolithic MoT, shared-KV model

**`bridge_mllm_dit`**:
A bridge-coupled MLLM and MMDiT paradigm (`InternVL-U`) where cross-paradigm session state is a compact conditioning bundle rather than full multi-turn VLM KV history.
_Avoid_: decoupled model, two-tower model

### Execution, Memory & Routing

**TriPool-VMM**:
The unified physical GPU memory pool shared across three virtual-address arenas: persistent KV (`Arena-1`), scoped transient VAE scratchpads (`Arena-2`), and drop-clean secondary expert weights (`Arena-3`).
_Avoid_: VMM cache, GPU allocator

**`expert_alpha`**:
The fraction (`[0.0, 1.0]`) of a worker's secondary generation expert blocks currently mapped in GPU HBM.
_Avoid_: residency ratio, weight warmth

**Path A / Path B**:
The two cross-paradigm transition routes: **Path A (`state_ship`)** transfers session state over interconnect to a warm peer GPU; **Path B (`in_place_morph`)** streams missing secondary expert weights into the current GPU in place.
_Avoid_: offload path, migration mode

**LECP CoW** (Longest Exact Causal Prefix Copy-on-Write):
Zero-copy sharing of identical multi-turn causal KV prefixes across classifier-free guidance (`CFG`) branches with copy-on-write divergence.
_Avoid_: prefix cache, KV dedup

**FlashPrefix-CFG**:
Exact two-pass shared-prefix attention with online-softmax log-sum-exp merge across diverging CFG branches.
_Avoid_: split attention, CFG flash

**GpuInPlaceLoopback**:
Zero-host in-GPU image loopback from VAE decode directly into ViT/VAE conditioning for subsequent interleaved turns.
_Avoid_: image loopback, fast loopback

**Exactness Red Line**:
The requirement that memory management, morphing, preemption, CFG prefix sharing, and GPU loopback preserve zero-approximation equivalence (`B=1` bit-exact / `SSIM = 1.0000` and zero benchmark quality degradation).
_Avoid_: lossless mode, accuracy guarantee

### Serving & Runtime Seams

**CrossfadeServingEngine**:
The deep online cluster runtime module owning persistent `CPTG` session residency, `Path A / Path B` routing, and worker execution behind an interactive per-turn interface.
_Avoid_: serving service, cluster API, engine wrapper

**UnifiedModelRuntime**:
The deep per-GPU worker module owning `TriPool-VMM`, expert paging, headroom coordination, session pinning, and telemetry above a narrow `ModelBackendAdapter` seam.
_Avoid_: model manager, GPU service

**ModelBackendAdapter**:
A concrete model execution adapter sitting at the worker runtime seam (`VllmOmniBagelAdapter`, `InternVLUAdapter`, `SyntheticModelAdapter`) that executes turn-coarse AR, DiT, and state-transfer operations.
_Avoid_: model plugin, model wrapper

**TransferViewLease**:
A zero-copy lease over flat device or host tensor views unifying packed and chunked-stream cross-GPU state transfer.
_Avoid_: transfer buffer, wire packet

**PreemptionController**:
The deep per-GPU worker module owning adaptive $k$-layer and sub-layer EDF preemption scheduling, 3-zone AR burst budgeting, and DiT-SLO slack tracking behind a narrow `ArTurnAdmitter` seam.
_Avoid_: preemption manager, scheduler wrapper

**ArTurnAdmitter**:
An adapter sitting at the `PreemptionController` seam that polls, classifies, resource-gates, admits, completes, and aborts preempting AR turns without mutating caller command payloads.
_Avoid_: admission callback, arrival hook

**HbmBudgetCoordinator**:
The deep Layer-4 `vmm/` module that arbitrates physical GPU memory across `TriPool-VMM`, PyTorch caching allocators, and external `vLLM-Omni` allocators while enforcing XFER-pin-safe headroom reclamation and Scoped-VAE gating.
_Avoid_: memory manager, allocator service

**CrossfadeAsyncOmni**:
The `vLLM-Omni`-compatible asynchronous serving facade translating multi-stage sampling parameters and deploy configs onto `CrossfadeServingEngine`.
_Avoid_: omni client, serving wrapper

**RunWindowOptions**:
An immutable evaluation-window configuration specifying warmup, steady, cooldown, think-time, and SLO-scaling parameters for offline benchmark sweeps without mutating runtime policy state.
_Avoid_: suite flags, sweep config
