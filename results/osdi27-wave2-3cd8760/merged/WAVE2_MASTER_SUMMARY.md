# Wave-2 Master Numbers Digest (Frozen SHA `3cd8760`)

Auto-generated from raw Wave-2 JSONs. Single source of truth for manuscript backfill.

## 1. BAGEL 40 GB 8xA100 Suite-A (incl. vLLM-Omni 0.30.0)

### q = 0.15 RPS
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 96.3% | 0.143 | 88.8% | 100.0% | 0 / 0 / 0 | 1.23s | 72.4ms | 31.7s | 107.8s | 38.89G | 1/170/0 |
| `monolithic_dp` | 95.9% | 0.143 | 90.0% | 100.0% | 0 / 0 / 0 | 1.99s | 52.9ms | 31.8s | 108.1s | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 95.9% | 0.143 | 88.8% | 100.0% | 0 / 0 / 0 | 2.85s | 52.8ms | 31.8s | 108.5s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc` | 95.0% | 0.142 | 87.5% | 100.0% | 0 / 0 / 0 | 1.11s | 53.1ms | 32.2s | 105.3s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 89.7% | 0.134 | 75.0% | 100.0% | 0 / 0 / 0 | 5.39s | 53.3ms | 34.9s | 117.4s | 39.49G | 171/0/0 |
| `vanilla_vllm_omni` | 97.1% | 0.145 | 92.5% | 100.0% | 0 / 0 / 0 | 1.01s | 64.8ms | 31.2s | 105.6s | 38.97G | 0/0/0 |

### q = 0.20 RPS
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 95.4% | 0.191 | 90.0% | 100.0% | 0 / 0 / 0 | 1.47s | 56.5ms | 31.8s | 104.8s | 38.91G | 3/175/0 |
| `monolithic_dp` | 90.0% | 0.180 | 76.3% | 100.0% | 0 / 0 / 0 | 6.06s | 52.7ms | 33.9s | 113.0s | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 90.0% | 0.180 | 75.0% | 100.0% | 0 / 0 / 0 | 6.65s | 52.3ms | 32.7s | 111.6s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc` | 89.5% | 0.179 | 76.3% | 100.0% | 0 / 0 / 0 | 2.29s | 52.8ms | 32.1s | 108.7s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 76.2% | 0.152 | 57.5% | 100.0% | 0 / 0 / 0 | 4.72s | 52.3ms | 63.8s | 131.2s | 39.49G | 178/0/0 |
| `vanilla_vllm_omni` | 89.5% | 0.179 | 75.0% | 100.0% | 0 / 0 / 0 | 18.46s | 65.0ms | 29.3s | 108.7s | 38.91G | 0/0/0 |

### q = 0.25 RPS
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 81.8% | 0.204 | 61.3% | 100.0% | 0 / 0 / 0 | 4.98s | 103.7ms | 38.6s | 115.7s | 38.95G | 15/171/0 |
| `monolithic_dp` | 77.7% | 0.194 | 53.8% | 98.8% | 1 / 0 / 0 | 18.95s | 52.6ms | 54.5s | 118.9s | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 80.6% | 0.201 | 56.3% | 100.0% | 0 / 0 / 0 | 17.12s | 52.8ms | 40.6s | 116.2s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc` | 75.2% | 0.188 | 52.5% | 100.0% | 0 / 0 / 0 | 5.78s | 55.4ms | 46.5s | 126.0s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 58.3% | 0.146 | 36.3% | 100.0% | 0 / 0 / 0 | 7.25s | 52.5ms | 124.9s | 265.2s | 39.49G | 186/0/0 |
| `static_nccl_fission_kvswap` | 60.3% | 0.151 | 35.0% | 100.0% | 0 / 0 / 0 | 4.89s | 53.3ms | 118.9s | 286.5s | 39.49G | 186/0/0 |
| `vanilla_vllm_omni` | 74.8% | 0.187 | 50.0% | 98.8% | 1 / 0 / 0 | 21.39s | 64.8ms | 35.3s | 113.0s | 38.97G | 0/0/0 |

### q = 0.40 RPS
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 66.0% | 0.264 | 52.5% | 100.0% | 0 / 0 / 0 | 5.33s | 100.8ms | 111.4s | 209.4s | 39.49G | 52/157/0 |
| `monolithic_dp` | 39.9% | 0.160 | 18.8% | 87.5% | 10 / 0 / 0 | 21.25s | 57.2ms | DNF | DNF | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 40.8% | 0.163 | 23.8% | 100.0% | 0 / 0 / 0 | 20.50s | 57.5ms | 120.2s | 240.6s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc` | 33.2% | 0.133 | 13.8% | 100.0% | 0 / 0 / 0 | 9.15s | 432.7ms | 100.3s | 213.3s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 47.1% | 0.188 | 27.5% | 100.0% | 0 / 0 / 0 | 4.40s | 53.3ms | 151.5s | 373.8s | 39.49G | 209/0/0 |
| `static_nccl_fission_kvswap` | 45.4% | 0.181 | 22.5% | 100.0% | 0 / 0 / 0 | 4.70s | 53.2ms | 168.9s | 395.3s | 39.49G | 209/0/0 |
| `vanilla_vllm_omni` | 22.3% | 0.089 | 10.0% | 95.0% | 5 / 0 / 0 | 46.64s | 66.4ms | 66.5s | 217.3s | 38.98G | 0/0/0 |

### q = 0.80 RPS
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 38.0% | 0.304 | 10.8% | 100.0% | 0 / 0 / 0 | 15.75s | 97.4ms | 235.2s | 471.6s | 39.49G | 142/204/0 |
| `monolithic_dp` | 14.6% | 0.117 | 6.7% | 65.0% | 59 / 0 / 0 | 46.78s | 63.1ms | DNF | DNF | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 12.4% | 0.099 | 5.0% | 100.0% | 0 / 0 / 0 | 55.26s | 60.7ms | 255.4s | 607.6s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc` | 14.9% | 0.119 | 3.3% | 99.2% | 1 / 0 / 0 | 23.57s | 372.4ms | 253.8s | 594.8s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 23.1% | 0.185 | 5.8% | 85.0% | 30 / 0 / 0 | 13.67s | 56.6ms | DNF | DNF | 39.49G | 304/0/0 |
| `static_nccl_fission_kvswap` | 29.2% | 0.234 | 8.3% | 100.0% | 0 / 0 / 0 | 10.76s | 56.9ms | 408.6s | 785.9s | 39.49G | 346/0/0 |
| `vanilla_vllm_omni` | 0.6% | 0.004 | 0.0% | 85.0% | 23 / 0 / 0 | 141.72s | 65.5ms | DNF | DNF | 38.98G | 0/0/0 |

### q = 1.10 RPS
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 28.8% | 0.317 | 5.5% | 100.0% | 0 / 0 / 0 | 29.95s | 92.9ms | 385.2s | 709.7s | 39.49G | 206/269/0 |
| `monolithic_dp` | 8.7% | 0.095 | 2.4% | 43.0% | 133 / 0 / 0 | 53.32s | 64.3ms | DNF | DNF | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 7.8% | 0.086 | 2.4% | 100.0% | 0 / 0 / 0 | 64.61s | 61.1ms | 340.2s | 837.4s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc` | 13.7% | 0.150 | 3.0% | 100.0% | 1 / 0 / 0 | 19.35s | 351.0ms | 335.0s | 934.3s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 13.7% | 0.150 | 1.2% | 65.5% | 87 / 0 / 0 | 39.85s | 61.2ms | DNF | DNF | 39.49G | 343/0/0 |
| `static_nccl_fission_kvswap` | 16.1% | 0.177 | 1.8% | 99.4% | 1 / 0 / 0 | 30.26s | 59.6ms | 466.0s | 1187.8s | 39.49G | 474/0/0 |
| `vanilla_vllm_omni` | 0.4% | 0.004 | 0.6% | 77.6% | 61 / 0 / 0 | 205.61s | 65.7ms | DNF | DNF | 38.98G | 0/0/0 |

## 2. LOO Ablations (q = 0.40 RPS)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_morphserve` | 59.7% | 0.239 | 32.5% | 100.0% | 0 / 0 / 0 | 8.72s | 100.5ms | 127.5s | 218.4s | 39.49G | 60/149/0 |
| `no_m1_tripool_vmm` | 61.3% | 0.245 | 40.0% | 100.0% | 0 / 0 / 0 | 7.27s | 96.9ms | 113.7s | 214.7s | 39.49G | 52/157/0 |
| `no_m1_scoped_vae` | 56.3% | 0.225 | 36.3% | 100.0% | 0 / 0 / 0 | 8.80s | 104.4ms | 128.8s | 222.7s | 39.49G | 55/154/0 |
| `no_m2_dual_path` | 61.3% | 0.245 | 35.0% | 100.0% | 0 / 0 / 0 | 6.03s | 102.5ms | 117.7s | 227.0s | 39.49G | 0/0/0 |
| `no_m2_pacer_numa` | 62.6% | 0.250 | 38.8% | 100.0% | 0 / 0 / 0 | 7.50s | 99.5ms | 119.6s | 207.6s | 39.49G | 52/157/0 |
| `no_m3_cow_loopback` | 60.9% | 0.244 | 37.5% | 93.8% | 7 / 0 / 0 | 10.19s | 100.8ms | 147.2s | DNF | 39.49G | 49/153/0 |
| `no_m4_layer_chunk` | 37.8% | 0.151 | 20.0% | 100.0% | 0 / 0 / 0 | 25.20s | 57.6ms | 97.0s | 192.1s | 39.49G | 66/143/0 |
| `no_queue_sched` | 53.8% | 0.215 | 31.3% | 100.0% | 0 / 0 / 0 | 10.35s | 100.8ms | 95.4s | 250.5s | 39.49G | 9/200/0 |
| `no_work_stealing` | 62.6% | 0.250 | 38.8% | 100.0% | 0 / 0 / 0 | 13.72s | 97.7ms | 114.4s | 216.1s | 39.49G | 46/163/0 |
| `naive_host_offload` | 35.3% | 0.141 | 15.0% | 86.3% | 14 / 0 / 0 | 22.36s | 55.5ms | DNF | DNF | 39.49G | 0/0/0 |

## 2. LOO Ablations (q = 1.10 RPS)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_morphserve` | 32.2% | 0.354 | 9.7% | 100.0% | 0 / 0 / 0 | 14.19s | 95.3ms | 446.1s | 725.7s | 39.49G | 215/260/0 |
| `no_m1_tripool_vmm` | 31.6% | 0.347 | 5.5% | 100.0% | 1 / 0 / 0 | 19.94s | 96.9ms | 495.5s | 673.8s | 39.49G | 210/264/0 |
| `no_m1_scoped_vae` | 29.8% | 0.328 | 7.3% | 100.0% | 0 / 0 / 0 | 16.82s | 96.1ms | 364.4s | 708.3s | 39.49G | 212/263/0 |
| `no_m2_dual_path` | 31.4% | 0.345 | 10.3% | 100.0% | 0 / 0 / 0 | 14.08s | 96.4ms | 407.1s | 1138.8s | 39.49G | 0/0/0 |
| `no_m2_pacer_numa` | 29.6% | 0.325 | 8.5% | 100.0% | 0 / 0 / 0 | 15.65s | 95.8ms | 426.5s | 724.4s | 39.49G | 211/264/0 |
| `no_m3_cow_loopback` | 27.0% | 0.297 | 6.7% | 92.1% | 20 / 0 / 0 | 15.39s | 96.5ms | DNF | DNF | 39.49G | 142/308/0 |
| `no_m4_layer_chunk` | 9.1% | 0.100 | 1.8% | 100.0% | 0 / 0 / 0 | 83.90s | 63.2ms | 364.8s | 711.5s | 39.49G | 222/253/0 |
| `no_queue_sched` | 31.2% | 0.343 | 8.5% | 100.0% | 0 / 0 / 0 | 10.97s | 95.2ms | 362.4s | 906.7s | 39.49G | 18/457/0 |
| `no_work_stealing` | 28.2% | 0.310 | 6.7% | 100.0% | 0 / 0 / 0 | 20.24s | 97.9ms | 418.2s | 716.4s | 39.49G | 195/280/0 |
| `naive_host_offload` | 10.9% | 0.119 | 2.4% | 44.2% | 139 / 0 / 0 | 55.79s | 66.7ms | DNF | DNF | 39.49G | 0/0/0 |
| `twostage_shm` | 6.0% | 0.066 | 0.0% | 38.2% | 5 / 0 / 156 | 55.22s | 61.3ms | DNF | DNF | 26.57G | 164/0/0 |

## 3. Phase-Shift 360s (q = 0.80 RPS)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 35.5% | 0.274 | 18.8% | 100.0% | 0 / 0 / 0 | 10.91s | 96.3ms | 309.7s | 682.0s | 39.49G | 213/276/0 |
| `monolithic_dp` | 19.2% | 0.148 | 7.7% | 58.2% | 109 / 0 / 0 | 50.00s | 63.9ms | DNF | DNF | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 18.1% | 0.139 | 9.6% | 100.0% | 0 / 0 / 0 | 61.96s | 63.8ms | 379.6s | 1007.4s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 18.5% | 0.142 | 3.4% | 74.3% | 67 / 0 / 0 | 29.99s | 60.8ms | DNF | DNF | 39.49G | 361/0/0 |
| `prism_tetriserve_coloc` | 18.5% | 0.142 | 8.8% | 97.3% | 7 / 0 / 0 | 15.51s | 171.7ms | 338.3s | 1089.0s | 39.49G | 0/0/0 |
| `static_2und_6gen` | 4.7% | 0.036 | 0.0% | 65.5% | 94 / 0 / 0 | 127.12s | 68.6ms | DNF | DNF | 39.49G | 310/0/0 |
| `static_6und_2gen` | 30.6% | 0.236 | 14.2% | 83.5% | 43 / 0 / 0 | 8.27s | 54.6ms | DNF | DNF | 39.49G | 408/0/0 |

## 3b. Phase-Shift 360s (q = 0.40 RPS)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 68.0% | 0.270 | 49.3% | 100.0% | 0 / 0 / 0 | 7.33s | 98.4ms | 130.1s | 261.7s | 39.49G | 64/181/0 |
| `monolithic_dp` | 51.6% | 0.205 | 32.1% | 91.0% | 12 / 0 / 0 | 19.31s | 55.7ms | DNF | DNF | 39.49G | 0/0/0 |
| `monolithic_kv_swap` | 49.1% | 0.195 | 32.1% | 99.3% | 1 / 0 / 0 | 17.82s | 52.9ms | 151.2s | 336.1s | 39.49G | 0/0/0 |
| `static_nccl_fission` | 44.6% | 0.177 | 26.1% | 94.8% | 7 / 0 / 0 | 5.90s | 53.3ms | 196.9s | DNF | 39.49G | 237/0/0 |
| `prism_tetriserve_coloc` | 41.1% | 0.163 | 29.1% | 100.0% | 0 / 0 / 0 | 5.92s | 430.2ms | 108.8s | 259.2s | 39.49G | 0/0/0 |
| `static_2und_6gen` | 27.7% | 0.110 | 6.7% | 91.0% | 12 / 0 / 0 | 16.84s | 60.2ms | DNF | DNF | 39.49G | 226/0/0 |
| `static_6und_2gen` | 42.1% | 0.167 | 23.9% | 98.5% | 2 / 0 / 0 | 3.96s | 53.5ms | 439.1s | 1111.7s | 39.49G | 243/0/0 |

## 4. BAGEL 35.0 GiB Hard Quota (q = 0.40 RPS)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 54.6% | 0.218 | 32.5% | 100.0% | 0 / 0 / 0 | 17.24s | 94.9ms | 127.2s | 216.1s | 33.94G | 105/17/87 |
| `monolithic_dp` | 53.8% | 0.215 | 27.5% | 66.3% | 40 / 0 / 0 | 10.66s | 53.8ms | DNF | DNF | 34.77G | 0/0/0 |
| `prism_tetriserve_coloc` | 41.6% | 0.166 | 18.8% | 68.8% | 40 / 0 / 0 | 8.24s | 58.8ms | DNF | DNF | 34.72G | 0/0/0 |
| `graceful_admission_coloc` | 60.1% | 0.240 | 36.3% | 53.8% | 15 / 39 / 0 | 6.20s | 53.3ms | DNF | DNF | 34.72G | 0/0/0 |
| `static_nccl_fission` | 45.4% | 0.181 | 20.0% | 90.0% | 10 / 0 / 0 | 7.31s | 53.2ms | DNF | DNF | 34.89G | 200/0/0 |
| `no_m1_tripool_vmm` | 63.4% | 0.254 | 40.0% | 92.5% | 9 / 0 / 0 | 6.97s | 94.8ms | DNF | DNF | 34.89G | 64/131/0 |
| `no_m1_scoped_vae` | 55.5% | 0.222 | 31.3% | 96.3% | 3 / 0 / 0 | 23.45s | 95.4ms | 209.0s | 295.9s | 34.86G | 69/109/29 |

## 4. BAGEL 35.0 GiB Hard Quota (q = 0.80 RPS)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 32.0% | 0.256 | 7.5% | 100.0% | 0 / 0 / 0 | 26.47s | 96.2ms | 263.3s | 514.3s | 33.98G | 243/17/86 |
| `monolithic_dp` | 12.7% | 0.101 | 4.2% | 35.0% | 113 / 0 / 0 | 22.70s | 61.8ms | DNF | DNF | 34.77G | 0/0/0 |
| `prism_tetriserve_coloc` | 12.7% | 0.101 | 5.8% | 58.3% | 80 / 0 / 0 | 17.28s | 374.7ms | DNF | DNF | 34.74G | 0/0/0 |
| `graceful_admission_coloc` | 21.5% | 0.172 | 6.7% | 46.7% | 12 / 90 / 0 | 9.93s | 198.1ms | DNF | DNF | 34.72G | 0/0/0 |
| `static_nccl_fission` | 23.1% | 0.185 | 5.8% | 69.2% | 49 / 0 / 0 | 12.69s | 58.3ms | DNF | DNF | 34.89G | 281/0/0 |
| `no_m1_tripool_vmm` | 37.7% | 0.302 | 8.3% | 91.7% | 19 / 0 / 0 | 13.27s | 94.7ms | DNF | DNF | 34.92G | 126/192/0 |
| `no_m1_scoped_vae` | 40.2% | 0.322 | 8.3% | 97.5% | 5 / 0 / 0 | 25.07s | 95.8ms | 390.9s | 566.7s | 34.87G | 167/138/36 |

## 5a. InternVL-U Regime A (40 GB, q = 1.60)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 66.2% | 1.059 | 33.9% | 100.0% | 0 / 0 / 0 | 2.24s | 44.3ms | 188.4s | 203.2s | 19.33G | 105/189/0 |
| `monolithic_dp` | 22.8% | 0.364 | 5.7% | 100.0% | 0 / 0 / 0 | 34.73s | 44.9ms | 125.7s | 191.2s | 17.57G | 0/0/0 |
| `static_nccl_fission` | 19.7% | 0.315 | 1.6% | 100.0% | 0 / 0 / 0 | 37.33s | 46.2ms | 162.3s | 216.9s | 11.33G | 294/0/0 |
| `prism_tetriserve_coloc` | 55.2% | 0.883 | 24.5% | 100.0% | 0 / 0 / 0 | 5.31s | 45.5ms | 163.0s | 196.3s | 17.89G | 0/0/0 |

## 5b. InternVL-U Regime B (12 GiB, q = 0.50 Crossover)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 97.5% | 0.488 | 92.5% | 100.0% | 0 / 0 / 0 | 0.46s | 44.8ms | 13.6s | 25.6s | 10.97G | 86/0/26 |
| `monolithic_dp` | 78.9% | 0.395 | 76.3% | 82.5% | 18 / 0 / 0 | 1.26s | 44.7ms | DNF | DNF | 11.76G | 0/0/0 |
| `static_nccl_fission` | 93.0% | 0.465 | 80.0% | 100.0% | 0 / 0 / 0 | 3.08s | 44.6ms | 13.2s | 26.5s | 11.11G | 112/0/0 |
| `prism_tetriserve_coloc` | 79.3% | 0.397 | 77.5% | 82.5% | 18 / 0 / 0 | 1.00s | 45.1ms | DNF | DNF | 11.72G | 0/0/0 |
| `graceful_admission_coloc` | 80.6% | 0.403 | 81.3% | 82.5% | 0 / 18 / 0 | 0.17s | 44.5ms | DNF | DNF | 10.82G | 0/0/0 |
| `naive_host_offload` | 91.7% | 0.459 | 78.8% | 100.0% | 0 / 0 / 0 | 3.53s | 45.6ms | 15.2s | 30.5s | 11.00G | 0/0/0 |

## 5c. InternVL-U Regime B (12 GiB, q = 1.20)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve` | 42.2% | 0.506 | 13.9% | 100.0% | 0 / 0 / 0 | 5.67s | 45.4ms | 110.4s | 144.9s | 11.16G | 164/2/54 |
| `monolithic_dp` | 41.1% | 0.493 | 21.5% | 83.3% | 36 / 0 / 0 | 8.28s | 45.1ms | DNF | DNF | 11.76G | 0/0/0 |
| `static_nccl_fission` | 32.6% | 0.391 | 6.3% | 100.0% | 0 / 0 / 0 | 25.81s | 44.6ms | 67.8s | 101.9s | 11.21G | 220/0/0 |
| `prism_tetriserve_coloc` | 57.3% | 0.688 | 36.1% | 83.3% | 36 / 0 / 0 | 4.70s | 45.0ms | DNF | DNF | 11.76G | 0/0/0 |
| `graceful_admission_coloc` | 71.3% | 0.856 | 58.3% | 83.3% | 0 / 36 / 0 | 2.72s | 45.1ms | DNF | DNF | 10.95G | 0/0/0 |
| `naive_host_offload` | 15.8% | 0.190 | 2.1% | 100.0% | 0 / 0 / 0 | 36.01s | 45.5ms | 102.3s | 162.6s | 11.05G | 0/0/0 |

## 6. Live 2x8 Multi-Node (16xA100, Ethernet)
| Policy / Variant | Turn SLO | Goodput | Sess SLO | Surv | OOM/Rej/Err | TTFT95 | TPOT95 | DiT95 | JCT95 | NVML | Ships/Hot/Morph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `morphserve@q=0.60` | 77.9% | 0.467 | 54.4% | 100.0% | 0 / 0 / 0 | 4.85s | 95.7ms | 42.9s | 108.2s | 38.46G | 26/233/0 |
| `morphserve@q=1.60` | 37.6% | 0.602 | 17.1% | 100.0% | 0 / 0 / 0 | 14.45s | 98.9ms | 231.9s | 482.5s | 39.49G | 319/372/0 |
| `static_nccl_fission@q=0.60` | 60.9% | 0.365 | 42.2% | 98.9% | 1 / 0 / 0 | 5.54s | 52.8ms | 112.2s | 229.1s | 39.49G | 258/0/0 |
| `static_nccl_fission@q=1.60` | 28.5% | 0.456 | 10.4% | 84.2% | 57 / 0 / 0 | 12.30s | 56.1ms | DNF | DNF | 39.49G | 606/0/0 |
| `prism_tetriserve_coloc@q=0.60` | 71.2% | 0.427 | 47.8% | 100.0% | 0 / 0 / 0 | 4.97s | 55.5ms | 43.7s | 126.1s | 39.49G | 0/0/0 |
| `prism_tetriserve_coloc@q=1.60` | 15.4% | 0.247 | 5.0% | 99.2% | 2 / 0 / 0 | 15.40s | 402.7ms | 250.1s | 681.0s | 39.49G | 0/0/0 |
| `monolithic_dp@q=0.60` | 74.2% | 0.445 | 47.8% | 98.9% | 2 / 0 / 0 | 23.99s | 52.5ms | 43.0s | 122.5s | 39.49G | 0/0/0 |
| `monolithic_dp@q=1.60` | 16.3% | 0.260 | 6.7% | 67.5% | 128 / 0 / 0 | 49.42s | 61.0ms | DNF | DNF | 39.49G | 0/0/0 |

## 7. Artifact Readiness Check
- `microbench/module1/module1-report.json`: **READY**
- `microbench/module2/module2-report.json`: **READY**
- `microbench/module3/module3-report.json`: **READY**
- `microbench/module4_full218/module4-report.json`: **READY**
- `microbench/branch2_green_ctx/branch2_green_ctx_pareto.json`: **READY**
- `microbench/branch3_cudagraph/branch3_m4_cudagraph_sensitivity.json`: **READY**
- `multinode_2x8/m25-multinode-2x8-e2e-report.json`: **READY**
