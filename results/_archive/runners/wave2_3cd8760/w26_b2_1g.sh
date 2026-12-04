#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage
OUT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/microbench/branch2_green_ctx"
mkdir -p "${OUT}"
python3 -u -m morphserve.bench.probe_innov2_green_ctx_piggyback \
  --device 0 \
  --output-json "${OUT}/branch2_green_ctx_pareto.json" \
  2>&1 | tee "${OUT}/run.log"
