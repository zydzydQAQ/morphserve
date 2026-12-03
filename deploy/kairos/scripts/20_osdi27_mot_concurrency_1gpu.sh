#!/usr/bin/env bash
# OSDI '27 Motivation Profiler (1x1 A100-40GB):
#   Live Multi-Session Concurrency HBM Wall for BAGEL-7B-MoT (unshared 3-way CFG vs LECP CoW
#   across concurrent 4-turn sessions + live 1024^2 batch-2 FLUX VAE decode spike + 40GB/80GB
#   exact capacity-continuum crossing points).
#
# Usage (submit as a 1x1 GPU Kairos job with KAIROS_BUILD=<sha> and MOUNT_SHARED=true):
#   bash /shared/data/MORPHSERVE/scripts/20_osdi27_mot_concurrency_1gpu.sh
set -euo pipefail

export KAIROS_RUN_ID="${KAIROS_RUN_ID:-mot_concurrency_1gpu_$(date -u +%Y%m%d_%H%M%S)}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

# Keep TMPDIR and any auxiliary caches strictly on container-local /tmp.
export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
export PIP_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/cache/pip"
mkdir -p "${TMPDIR}" "${PIP_CACHE_DIR}"

_enforce_shared_storage_stopline() {
  local shared_root="${KAIROS_SHARED_ROOT:-/shared}"
  local max_gib="${KAIROS_MAX_USED_GIB:-805}"
  local max_pct="${KAIROS_MAX_PERCENT:-80}"
  local df_line used_gib used_pct
  df_line=$(df -P -BG "${shared_root}" | awk 'NR==2 {print $3, $5}')
  used_gib=$(echo "${df_line}" | awk '{gsub(/[^0-9]/, "", $1); print $1}')
  used_pct=$(echo "${df_line}" | awk '{gsub(/[^0-9]/, "", $2); print $2}')
  if [ -z "${used_gib}" ] || [ -z "${used_pct}" ]; then
    echo "error: failed to parse df -P -BG output for ${shared_root}: ${df_line}" >&2
    exit 1
  fi
  if [ "${used_gib}" -gt "${max_gib}" ] || [ "${used_pct}" -gt "${max_pct}" ]; then
    echo "error: ${shared_root} stop-line breached (used=${used_gib}G > ${max_gib}G or pct=${used_pct}% > ${max_pct}%); stopping immediately" >&2
    exit 1
  fi
  kairos_check_shared_storage
}

_enforce_shared_storage_stopline

BAGEL_DIR="${MORPHSERVE_BAGEL_MODEL_DIR:-${MODELS}/BAGEL-7B-MoT}"
CONCURRENCY_LIST="${MORPHSERVE_CONCURRENCY_LIST:-1,2,4,8,12,16,24}"
TURNS="${MORPHSERVE_TURNS:-4}"
VAE_RES="${MORPHSERVE_VAE_RES:-1024}"
VAE_BATCH="${MORPHSERVE_VAE_BATCH:-2}"
DIT_STEPS="${MORPHSERVE_DIT_STEPS:-2}"
RUN_HW_CONTRAST="${MORPHSERVE_RUN_HW_CONTRAST:-0}"

if [ ! -f "${BAGEL_DIR}/MODEL_MANIFEST.json" ]; then
  echo "error: verified BAGEL-7B-MoT not found at ${BAGEL_DIR}" >&2
  exit 1
fi

# Ensure BUILD_INFO.json is present inside RUN_DIR alongside runtime artifacts.
if [ -f "${BUILD}/BUILD_INFO.json" ] && [ ! -f "${RUN_DIR}/BUILD_INFO.json" ]; then
  cp "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/BUILD_INFO.json"
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --memory-summary "${RUN_DIR}/memory-summary.json" &
SAMPLER_PID=$!

_cleanup() {
  if [ -n "${SAMPLER_PID:-}" ] && kill -0 "${SAMPLER_PID}" 2>/dev/null; then
    kill -TERM "${SAMPLER_PID}" 2>/dev/null || true
    wait "${SAMPLER_PID}" 2>/dev/null || true
  fi
  SAMPLER_PID=""
  rm -rf "${MORPHSERVE_LOCAL_TMP}" /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

OUT_JSON="${RUN_DIR}/mot-concurrency-hbm.json"
PROBE_DIR="${MORPHSERVE_PROBE_DIR:-}"
echo "== [OSDI '27 Motivation 1x1 GPU] model=${BAGEL_DIR} C=${CONCURRENCY_LIST} turns=${TURNS} vae=${VAE_RES}x${VAE_RES} b=${VAE_BATCH} probe_dir=${PROBE_DIR:-pkg}"

if [ -n "${PROBE_DIR}" ] && [ -f "${PROBE_DIR}/probe_mot_concurrency_hbm.py" ]; then
  PROBE_CONC_CMD=(python3 "${PROBE_DIR}/probe_mot_concurrency_hbm.py")
else
  PROBE_CONC_CMD=(python3 -m morphserve.bench.probe_mot_concurrency_hbm)
fi

if [ -n "${PROBE_DIR}" ] && [ -f "${PROBE_DIR}/probe_mot_hw_contrast.py" ]; then
  PROBE_HW_CMD=(python3 "${PROBE_DIR}/probe_mot_hw_contrast.py")
else
  PROBE_HW_CMD=(python3 -m morphserve.bench.probe_mot_hw_contrast)
fi

# Fast offline dry-run sanity check (<1s) before loading 27.5 GiB weights.
"${PROBE_CONC_CMD[@]}" --dry-run --output-json "${MORPHSERVE_LOCAL_TMP}/dry_conc.json" >/dev/null

"${PROBE_CONC_CMD[@]}" \
  --model-dir "${BAGEL_DIR}" \
  --concurrency-list "${CONCURRENCY_LIST}" \
  --turns "${TURNS}" \
  --vae-res "${VAE_RES}" \
  --vae-batch "${VAE_BATCH}" \
  --dit-steps "${DIT_STEPS}" \
  --output-json "${OUT_JSON}"

if [ "${RUN_HW_CONTRAST}" = "1" ]; then
  _enforce_shared_storage_stopline
  "${PROBE_HW_CMD[@]}" \
    --model-dir "${BAGEL_DIR}" \
    --skip-multi-gpu \
    --output-json "${RUN_DIR}/mot-hw-contrast-1gpu.json"
fi

_enforce_shared_storage_stopline
echo "== OSDI '27 Motivation Multi-Session Concurrency HBM Wall completed cleanly: ${OUT_JSON}"
