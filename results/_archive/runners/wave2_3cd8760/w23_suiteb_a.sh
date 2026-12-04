#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}/vllm_omni" "${OUT_ROOT}/suite_b_q080" "${OUT_ROOT}/phase_shift_q040"

echo "==== [W2.3-A] START vLLM-Omni 0.30.0 @ q=1.10 (completes 6-QPS Fig.6a/b) $(date -Is) ===="
python3 -u -m morphserve.bench.run_vllm_omni_baseline_8gpu \
  --suite "${BENCH_DIR}/suites/main_mix_v2_80.json" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output "${OUT_ROOT}/vllm_omni/vllm_omni_q1p10.json" \
  --num-gpus 8 \
  --offered-qps 1.10 \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/vllm_omni/run_q1p10.log"

kairos_check_shared_storage
echo "==== [W2.3-A] START Suite-B (phase_shift q=0.80 + static_skews + live exactness) $(date -Is) ===="
python3 -u -m morphserve.bench.run_phase2_bagel_main \
  --mode suite_b \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/suite_b_q080" \
  --num-gpus 8 \
  --phase-shift-qps 0.80 \
  --include-static-skews \
  --skew-qps 0.80 \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/suite_b_q080/run.log"

kairos_check_shared_storage
echo "==== [W2.3-A] START phase_shift_360s @ q=0.40 $(date -Is) ===="
python3 -u "${OUT_ROOT}/_runners/run_w23_phaseshift_q040.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/phase_shift_q040" \
  --qps 0.40 \
  --num-gpus 8 \
  2>&1 | tee "${OUT_ROOT}/phase_shift_q040/run.log"
echo "==== [W2.3-A] ALL DONE $(date -Is) ===="
