#!/usr/bin/env bash
# OSDI '27 Motivation Supplement S3 (1x8 A100-40GB):
#   Live 8xA100 DirectNcclMesh Single-Hop (zero gamma=2) Multi-Tier Transfer Crossover Probe
#   across real CPTG state payloads (0.44 MiB InternVL-U bridge, 4.92 MiB BAGEL T0,
#   977.92 / 1,302.77 / 1,953.55 MiB BAGEL T3) under solo 1-pair & contended 4-pair
#   intra-half and cross-socket regimes.
set -euo pipefail

export KAIROS_RUN_ID="${KAIROS_RUN_ID:-ms-mot-sup-s3-8g-r1}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
export LD_LIBRARY_PATH="${BUILD}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "${TMPDIR}"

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
  if [ "${used_gib}" -gt "${max_gib}" ] || [ "${used_pct}" -ge "${max_pct}" ]; then
    echo "error: ${shared_root} stop-line breached (used=${used_gib}G > ${max_gib}G or pct=${used_pct}% >= ${max_pct}%); stopping" >&2
    exit 1
  fi
  kairos_check_shared_storage
}

_enforce_shared_storage_stopline

PROBE_DIR="${MORPHSERVE_PROBE_DIR:-/shared/data/MORPHSERVE/scripts/mot_supplements}"

if [ -f "${BUILD}/BUILD_INFO.json" ] && [ ! -f "${RUN_DIR}/BUILD_INFO.json" ]; then
  cp "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/BUILD_INFO.json"
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json"

_cleanup() {
  rm -rf "${MORPHSERVE_LOCAL_TMP}" /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

echo "== [S3] Running 8xA100 DirectNcclMesh single-hop (gamma=1) crossover probe"
python3 "${PROBE_DIR}/probe_mot_supplements.py" \
  --mode singlehop-8gpu-crossover \
  --iters 10 \
  --output-json "${RUN_DIR}/singlehop-crossover-probe.json"

_enforce_shared_storage_stopline
echo "== [S3] SINGLE-HOP 8-GPU PROBE COMPLETED CLEANLY in ${RUN_DIR}"
