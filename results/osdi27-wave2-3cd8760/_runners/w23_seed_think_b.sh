#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}/seed_variance" "${OUT_ROOT}/think_time"

echo "==== [W2.3-B] START 3-Seed Variance (q=0.20, 0.25; seeds=2026,2027,2028) $(date -Is) ===="
python3 -u "${OUT_ROOT}/_runners/run_w23_3seed.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/seed_variance" \
  --num-gpus 8 \
  --qps-points "0.20,0.25" \
  --seeds "2026,2027,2028" \
  --policies "morphserve,prism_tetriserve_coloc" \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/seed_variance/run.log"

kairos_check_shared_storage
echo "==== [W2.3-B] START Think-Time Swap-vs-Recompute Sweep (0,5,15,30s @ q=0.60) $(date -Is) ===="
python3 -u -m morphserve.bench.run_phase2_bagel_main \
  --mode think_time_sweep \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/think_time" \
  --num-gpus 8 \
  --think-qps 0.60 \
  --think-times "0.0,5.0,15.0,30.0" \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/think_time/run.log"
echo "==== [W2.3-B] ALL DONE $(date -Is) ===="
