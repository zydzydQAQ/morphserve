#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/multinode_2x8"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}"

echo "==== [W2.5] START 2x8 Multinode rank=${RANK:-0} world=${WORLD_SIZE:-2} master=${MASTER_ADDR:-unset}:${MASTER_PORT:-unset} $(date -Is) ===="
python3 -u -m morphserve.bench.validate_phase2_multinode_2x8 \
  --output-dir "${OUT_ROOT}" \
  --mode both \
  --gpus-per-node 8 \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --qps-points "0.60,1.60" \
  --min-steady-sessions 80 \
  --policies "morphserve,static_nccl_fission,prism_tetriserve_coloc,monolithic_dp" \
  --model-family bagel \
  2>&1 | tee "${OUT_ROOT}/run_rank${RANK:-0}.log"
echo "==== [W2.5] ALL DONE rank=${RANK:-0} $(date -Is) ===="
