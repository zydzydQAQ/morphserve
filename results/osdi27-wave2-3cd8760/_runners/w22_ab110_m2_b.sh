#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}/ablations_q110" "${OUT_ROOT}/microbench/module2"

echo "==== [W2.2-B] START 9-LOO + naive_host_offload @ q=1.10 $(date -Is) ===="
python3 -u "${OUT_ROOT}/_runners/run_w22_ablations.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/ablations_q110" \
  --qps 1.10 \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --include-refs "twostage_shm,naive_host_offload" \
  2>&1 | tee "${OUT_ROOT}/ablations_q110/run.log"

kairos_check_shared_storage
echo "==== [W2.2-B] START Module-2 8-GPU dualpath microbench $(date -Is) ===="
python3 -u -m morphserve.bench.validate_module2_dualpath \
  --model-dir "${MODEL}" \
  --output-dir "${OUT_ROOT}/microbench/module2" \
  2>&1 | tee "${OUT_ROOT}/microbench/module2/run.log"
echo "==== [W2.2-B] ALL DONE $(date -Is) ===="
