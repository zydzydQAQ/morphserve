#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage
OUT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/microbench/module4_full218"
mkdir -p "${OUT}"
python3 -u -m morphserve.bench.validate_module4_preemption \
  --model-dir "${MODELS}/BAGEL-7B-MoT" \
  --bench-dir "${DATA}/benchmarks/interleaved-bench-v2" \
  --output-dir "${OUT}" \
  --mmvet-max-questions 0 \
  --mmvet-max-tokens 384 \
  --mmvet-scorer both \
  --include-batch-invariant \
  2>&1 | tee "${OUT}/run.log"
