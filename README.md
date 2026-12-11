# Crossfade

**Crossfade** is an elastic serving engine for unified multimodal models (e.g., BAGEL-7B-MoT, InternVL-U) executing interleaved autoregressive (AR) understanding and diffusion (DiT) generation sessions under joint AR/DiT SLOs.

## Two-Plane Deep-Module Architecture

```text
Crossfade/
├── include/crossfade/          # C++17 public headers (control & vmm strictly isolated)
│   ├── control/                # topology_atlas.h, cluster_router.h, gpu_wait_queue.h, edf_scheduler.h
│   └── vmm/                    # common.h, page_backend.h, tripool_vmm.h, numa_mirror.h, peer_transport.h
├── src/crossfade/              # C++17 implementations + pybind11 extensions (_control*.so, _vmm*.so)
│   ├── control/                # Pure scheduling/routing core + bindings.cc (zero CUDA/OS/vmm deps)
│   └── vmm/                    # TriPool-VMM, NUMA mirror, peer transport + bindings.cc (exports cf_alloc/cf_free)
├── runtime/                    # Flat Python data plane (mapped to package `crossfade`)
│   ├── __init__.py             # Lazy pybind11 loader (`control_ext()`, `vmm_ext()`) & package API
│   ├── config.py, protocol.py, telemetry.py
│   ├── vmm.py, memory.py, preempt.py, worker.py
│   ├── orchestrator.py, fleet.py
│   ├── kernels.py              # CoW CFG prefix cache + FA2, float64 GPU loopback, batch-invariant decode
│   ├── vllm_bridge.py          # Sole `vllm` / `vllm_omni` importer (strict quarantine)
│   └── bagel.py, bagel_interceptor.py, internvl_u.py
├── bench/                      # Evaluation harness & AST-isolated comparison baselines
│   ├── cli.py                  # Unified CLI (`bagel`, `internvl_u`, `synthetic`; single & 2x8 multi-node)
│   ├── policies.py, workloads.py, metrics.py, exactness.py, t1_robustness.py
│   └── baselines/              # Monolithic, Prism, Static-Fission, TetriServe, vLLM-Omni (zero Crossfade engine imports)
├── scripts/                    # build.sh, test.sh, run.sh, fetch_hf.py, calibrate_hw.py
├── tests/                      # C++ tests (`tests/cpp/`) + 6 flat Python suites (`tests/test_*.py`)
├── third_party/                # Vendored kvcached & TetriServe upstream sources
├── docs/ARCHITECTURE.md        # Architecture, physical pillars & invariants
└── results/                    # Immutable OSDI '27 canonical experimental ledger (read-only)
```

## Build & Verification

```bash
# 1. Build C++17 libraries, pybind11 extensions (_control, _vmm), and C++ tests
bash scripts/build.sh

# 2. Run full verification gate (build + ldd/nm ABI checks + CTest + pytest)
bash scripts/test.sh

# 3. Optional: standard CMake + CTest build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Running Evaluations & Utilities

```bash
# BAGEL-7B-MoT QPS sweep or LOO ablation
bash scripts/run.sh --model bagel --mode qps_sweep --qps-list 0.20,0.40,0.80 --out-dir out_bagel
bash scripts/run.sh --model bagel --mode ablation --qps-list 0.40 --out-dir out_ablation

# InternVL-U under constrained HBM quota
bash scripts/run.sh --model internvl_u --quota-gib 12.0 --qps-list 0.40 --out-dir out_ivlu

# 2x8 Multi-Node cross-node routing check or distributed serving
bash scripts/run.sh --model bagel --role routing_check
bash scripts/run.sh --model bagel --role master --num-nodes 2 --gpus-per-node 8 --out-dir out_2x8

# Offline synthetic benchmark & T1 robustness sweep (no GPU required)
bash scripts/run.sh --model synthetic --num-gpus 2 --num-sessions 12 --out-dir out_synth
python3 -m bench.t1_robustness --synthetic --out-json out_t1_robustness.json

# Isolated external baselines (Monolithic / Prism / Static-Fission / TetriServe / vLLM-Omni)
python3 -m bench.baselines.runner --help

# Model staging / offline verification & hardware fabric calibration
python3 scripts/fetch_hf.py --verify-offline /path/to/model
python3 scripts/calibrate_hw.py --help
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the three orthogonal technical pillars, plane boundaries, and system invariants.
