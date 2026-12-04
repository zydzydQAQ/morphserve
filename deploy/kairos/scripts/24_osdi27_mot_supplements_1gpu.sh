#!/usr/bin/env bash
# OSDI '27 Motivation Supplements S1 + S2 + S4 (1x1 A100-40GB):
#   S1: Full VMM granularity sweep (2,4,8,16,32,64,128,256 MiB) + live TriPoolVMM
#       64 MiB -> 32x2 MiB carve, 32x2 MiB -> 64 MiB bundle, & 500-cycle churn stability
#   S2: BAGEL-7B-MoT live multi-session concurrency HBM wall with single-image
#       1024^2 VAE decode (b=1, +3.5 GiB spike) across C = 1..12
#   S4: BAGEL 28-layer CUDA-event CV (512^2 & 1024^2) + long-AR (128 tok, 2 staggered streams)
#       4-arm preemption comparison at 512^2 (20 steps) & 1024^2 (10 steps) + InternVL-U
#       live unloaded AR TPOT & 20-block diffusion granularity/CV at 512^2 & 1024^2.
set -euo pipefail

export KAIROS_RUN_ID="${KAIROS_RUN_ID:-ms-mot-sup-s124-1g-r1}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
export PIP_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/cache/pip"
export LD_LIBRARY_PATH="${BUILD}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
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
  if [ "${used_gib}" -gt "${max_gib}" ] || [ "${used_pct}" -ge "${max_pct}" ]; then
    echo "error: ${shared_root} stop-line breached (used=${used_gib}G > ${max_gib}G or pct=${used_pct}% >= ${max_pct}%); stopping" >&2
    exit 1
  fi
  kairos_check_shared_storage
}

_enforce_shared_storage_stopline

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
IVLU_DIR="${MODELS}/InternVL-U"
VENDOR_DIR="${DATA}/vendor/internvlu_pkg"
if [ -d "${DATA}/benchmarks/interleaved-bench-v2" ]; then
  BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
else
  BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v1"
fi
PROBE_DIR="${MORPHSERVE_PROBE_DIR:-/shared/data/MORPHSERVE/scripts/mot_supplements}"

if [ -f "${BUILD}/BUILD_INFO.json" ] && [ ! -f "${RUN_DIR}/BUILD_INFO.json" ]; then
  cp "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/BUILD_INFO.json"
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}" \
  --model-dir "internvlu=${IVLU_DIR}"

_cleanup() {
  rm -rf "${MORPHSERVE_LOCAL_TMP}" /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

# ------------------------------------------------------------------------------
# S1: Full VMM Granularity Sweep (2..256 MiB) + Carve/Bundle + 500-Cycle Churn
# ------------------------------------------------------------------------------
if [ "${SKIP_S1:-0}" != "1" ]; then
echo "== [S1 / Part A] Compiling tripool_vmm_probe in container /tmp against ${BUILD}/lib/libmorphserve_core.so"
VMM_BIN="${MORPHSERVE_LOCAL_TMP}/tripool_vmm_probe"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Wpedantic -fPIC -pthread \
  -I"${BUILD}/include" -I"${BUILD}/deploy/kairos/deps/nlohmann3.11.3" \
  "${PROBE_DIR}/tripool_vmm_probe.cpp" \
  -L"${BUILD}/lib" -Wl,-rpath,"${BUILD}/lib" -lmorphserve_core -ldl \
  -o "${VMM_BIN}"

echo "== [S1 / Part A] Running VMM granularity sweep: 2,4,8,16,32,64,128,256 MiB"
"${VMM_BIN}" \
  --sweep-mibs 2,4,8,16,32,64,128,256 \
  --json-out "${RUN_DIR}/vmm-bench-full.json"

echo "== [S1 / Part B] Running TriPoolVMM carve/bundle & 500-cycle churn stability"
python3 "${PROBE_DIR}/probe_mot_supplements.py" \
  --mode vmm-carve-bench \
  --churn-cycles 500 \
  --output-json "${RUN_DIR}/vmm-carve-bundle.json"

python3 - "${RUN_DIR}/vmm-bench-full.json" "${RUN_DIR}/vmm-carve-bundle.json" "${RUN_DIR}/vmm-bench-full-carve.json" <<'PY'
import json, sys
from pathlib import Path

a = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
b = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
merged = dict(a)
merged["carve_bundle_stability"] = b
merged["status"] = "ok" if (a.get("status") == "ok" and b.get("status") == "ok") else "failed"
Path(sys.argv[3]).write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
print(f"[S1] Merged report written to {sys.argv[3]} (status={merged['status']})", flush=True)
if merged["status"] != "ok":
    raise SystemExit("error: S1 failed")
PY

_enforce_shared_storage_stopline
fi

# ------------------------------------------------------------------------------
# S2: BAGEL-7B-MoT 1024^2 Single-Image VAE (b=1) Concurrency HBM Sweep (C=1..12)
# ------------------------------------------------------------------------------
if [ "${SKIP_S2:-0}" != "1" ]; then
echo "== [S2] Running BAGEL-7B-MoT 1024^2 b=1 concurrency HBM sweep (C=1,2,3,4,5,6,8,10,12)"
python3 -m morphserve.bench.probe_mot_concurrency_hbm \
  --model-dir "${BAGEL_DIR}" \
  --vae-res 1024 \
  --vae-batch 1 \
  --concurrency-list "1,2,3,4,5,6,8,10,12" \
  --turns 4 \
  --dit-steps 2 \
  --output-json "${RUN_DIR}/mot-concurrency-b1-hbm.json"

_enforce_shared_storage_stopline
fi

# ------------------------------------------------------------------------------
# S4: BAGEL 28L CV + Long-AR (128 tok) Whole-Turn Double-Kill (512^2 & 1024^2) + InternVL-U
# ------------------------------------------------------------------------------
echo "== [S4] Running BAGEL 28L CV + 128-tok whole-turn preemption (512^2 & 1024^2) + InternVL-U profile"
python3 "${PROBE_DIR}/probe_mot_supplements.py" \
  --mode whole-turn-1024-and-ivlu \
  --bagel-dir "${BAGEL_DIR}" \
  --ivlu-dir "${IVLU_DIR}" \
  --vendor-dir "${VENDOR_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --ar-tokens 128 \
  --output-json "${RUN_DIR}/whole_turn_1024_and_ivlu_profile.json"

_enforce_shared_storage_stopline
echo "== [S1 + S2 + S4] ALL PROBES COMPLETED CLEANLY in ${RUN_DIR}"
