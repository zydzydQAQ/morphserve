#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage
OUT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/microbench/module3"
mkdir -p "${OUT}"
python3 -u -m morphserve.bench.validate_module3_cfg_loopback \
  --model-dir "${MODELS}/BAGEL-7B-MoT" \
  --output-dir "${OUT}" \
  2>&1 | tee "${OUT}/run.log"
