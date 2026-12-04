#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/suite_a"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}"

for POL in monolithic_kv_swap static_nccl_fission; do
  kairos_check_shared_storage
  P_OUT="${OUT_ROOT}/${POL}"
  mkdir -p "${P_OUT}"
  echo "==== [W2.1-B] START policy=${POL} (6 QPS) $(date -Is) ===="
  python3 -u -m morphserve.bench.run_phase2_bagel_main \
    --mode suite_a \
    --model-dir "${MODEL}" \
    --bench-root "${BENCH_DIR}" \
    --output-dir "${P_OUT}" \
    --num-gpus 8 \
    --qps-points "0.15,0.20,0.25,0.40,0.80,1.10" \
    --min-steady-sessions 80 \
    --policies "${POL}" \
    --skip-ablations \
    2>&1 | tee "${P_OUT}/run.log"
  echo "==== [W2.1-B] DONE policy=${POL} $(date -Is) ===="
done

for POL in static_nccl_fission_kvswap twostage_shm; do
  kairos_check_shared_storage
  P_OUT="${OUT_ROOT}/${POL}"
  mkdir -p "${P_OUT}"
  echo "==== [W2.1-B] START policy=${POL} (4 QPS) $(date -Is) ===="
  python3 -u -m morphserve.bench.run_phase2_bagel_main \
    --mode suite_a \
    --model-dir "${MODEL}" \
    --bench-root "${BENCH_DIR}" \
    --output-dir "${P_OUT}" \
    --num-gpus 8 \
    --qps-points "0.25,0.40,0.80,1.10" \
    --min-steady-sessions 80 \
    --policies "${POL}" \
    --skip-ablations \
    2>&1 | tee "${P_OUT}/run.log"
  echo "==== [W2.1-B] DONE policy=${POL} $(date -Is) ===="
done
echo "==== [W2.1-B] ALL DONE $(date -Is) ===="
