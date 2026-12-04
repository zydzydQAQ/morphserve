#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/internvl_u"
IVLU_MODEL="${MODELS}/InternVL-U"
IVLU_VENDOR="${DATA}/vendor/internvlu_pkg"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}/dual_regime_q160_120" "${OUT_ROOT}/regime_b_12g_q050"

echo "==== [W2.4-B] START InternVL-U Regime A (40GB q=1.60 + Parity) & Regime B (12GiB q=1.20, 6 policies) $(date -Is) ===="
python3 -u -m morphserve.bench.validate_phase2_internvl_u \
  --model-dir "${IVLU_MODEL}" \
  --vendor-dir "${IVLU_VENDOR}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/dual_regime_q160_120" \
  --num-gpus 8 \
  --qps 1.6 \
  --constrained-gib 12.0 \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/dual_regime_q160_120/run.log"

kairos_check_shared_storage
echo "==== [W2.4-B] START InternVL-U Regime B 12 GiB Moderate Load q=0.50 (P1-1 crossover, 6 policies) $(date -Is) ===="
python3 -u /shared/output/MORPHSERVE/osdi27-wave2-3cd8760/_runners/run_w24_ivlu_12g_q050.py \
  --model-dir "${IVLU_MODEL}" \
  --vendor-dir "${IVLU_VENDOR}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/regime_b_12g_q050" \
  --num-gpus 8 \
  --qps 0.50 \
  --constrained-gib 12.0 \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/regime_b_12g_q050/run.log"
echo "==== [W2.4-B] ALL DONE $(date -Is) ===="
