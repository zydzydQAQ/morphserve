#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}/ablations_q040" "${OUT_ROOT}/vllm_omni"

echo "==== [W2.2-A] START 9-LOO + naive_host_offload @ q=0.40 $(date -Is) ===="
python3 -u "${OUT_ROOT}/_runners/run_w22_ablations.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/ablations_q040" \
  --qps 0.40 \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --include-refs "naive_host_offload" \
  2>&1 | tee "${OUT_ROOT}/ablations_q040/run.log"

echo "==== [W2.2-A] START vLLM-Omni 0.30.0 8-GPU baseline $(date -Is) ===="
for Q in 0.15 0.20 0.25 0.40 0.80; do
  kairos_check_shared_storage
  QTAG="${Q/./p}"
  python3 -u -m morphserve.bench.run_vllm_omni_baseline_8gpu \
    --suite "${BENCH_DIR}/suites/main_mix_v2_80.json" \
    --model-dir "${MODEL}" \
    --bench-root "${BENCH_DIR}" \
    --output "${OUT_ROOT}/vllm_omni/vllm_omni_q${QTAG}.json" \
    --num-gpus 8 \
    --offered-qps "${Q}" \
    --min-steady-sessions 80 \
    2>&1 | tee "${OUT_ROOT}/vllm_omni/run_q${QTAG}.log"
done
echo "==== [W2.2-A] ALL DONE $(date -Is) ===="
