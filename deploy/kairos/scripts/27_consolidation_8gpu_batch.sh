#!/usr/bin/env bash
# Tier-1 Consolidation 8xA100 Batch Runner (resumable, same-node paired, Guard=OFF).
set -euo pipefail

export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/scripts/build_stage.sh\"}"

: "${CONSOLIDATION_BATCH:?set CONSOLIDATION_BATCH (b1_rate40_and_ps|b2_rate35_and_abl35|b3_slo_scale|b4_bursty_cv)}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
OUT_ROOT="${CONSOLIDATION_OUT_ROOT:-${OUTPUT}/osdi27-consolidation-${KAIROS_BUILD}}"
mkdir -p "${OUT_ROOT}/${CONSOLIDATION_BATCH}"

if [ ! -f "${MODEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench manifest" >&2
  exit 1
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${OUT_ROOT}/${CONSOLIDATION_BATCH}/runtime-facts.json" \
  --model-dir "bagel=${MODEL_DIR}"
cp -f "${BUILD}/BUILD_INFO.json" "${OUT_ROOT}/${CONSOLIDATION_BATCH}/BUILD_INFO.json"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --memory-summary "${OUT_ROOT}/${CONSOLIDATION_BATCH}/memory-summary.json" &
SAMPLER_PID=$!

_cleanup() {
  if [ -n "${SAMPLER_PID:-}" ] && kill -0 "$SAMPLER_PID" 2>/dev/null; then
    kill -TERM "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
  fi
  SAMPLER_PID=""
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_m23* /tmp/ms_cons_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

# Single-process import pre-warm: populates local overlayfs/NFS page cache serially before 8x mp.spawn.
echo "== Pre-warming Python/vLLM-Omni import cache (single process) ..."
python3 -c "import torch, transformers, diffusers, vllm, vllm_omni; from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache" || true

python3 "${BUILD}/deploy/kairos/scripts/consolidation_batch_driver.py" \
  --batch "${CONSOLIDATION_BATCH}" \
  --model-dir "${MODEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --output-root "${OUT_ROOT}" \
  --num-gpus 8

kairos_check_shared_storage
echo "== Consolidation 8-GPU batch ${CONSOLIDATION_BATCH} completed cleanly: ${OUT_ROOT}"
