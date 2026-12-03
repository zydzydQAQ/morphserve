#!/usr/bin/env bash
# OSDI '27 Vanilla Upstream vLLM-Omni 8-GPU End-to-End Baseline Sweep (Interleaved-Bench v2).
# Runs stock vllm_omni BAGEL workers across 8 GPUs with ZERO MorphServe VMM/CoW/preemption hooks.
# Usage (submit as an 8xA100 Kairos job with KAIROS_BUILD=<sha> and MOUNT_SHARED=true):
#   bash /shared/data/MORPHSERVE/scripts/19_osdi27_v2_vllm_omni_8gpu.sh
set -euo pipefail

export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

kairos_check_shared_storage

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v1}"
SUITE_PATH="${BENCH_DIR}/suites/${MORPHSERVE_SUITE:-main_mix_v2_80.json}"
NUM_GPUS="${MORPHSERVE_NUM_GPUS:-8}"
BACKEND="${VLLM_OMNI_BACKEND:-vllm_omni_pipeline}"
QPS_LIST="${MORPHSERVE_QPS_LIST:-0.05 0.10 0.15 0.25 0.30 0.40 0.50 0.80 1.10}"

if [ ! -f "${BAGEL_DIR}/MODEL_MANIFEST.json" ]; then
  echo "error: verified BAGEL-7B-MoT not found at ${BAGEL_DIR}" >&2
  exit 1
fi
if [ ! -f "${SUITE_PATH}" ]; then
  echo "error: suite not found at ${SUITE_PATH}" >&2
  exit 1
fi

OUT_BASE="${RUN_DIR}/vanilla_vllm_omni_8gpu"
mkdir -p "${OUT_BASE}"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --memory-summary "${RUN_DIR}/memory-summary.json" &
SAMPLER_PID=$!

_cleanup() {
  if [ -n "${SAMPLER_PID:-}" ] && kill -0 "$SAMPLER_PID" 2>/dev/null; then
    kill -TERM "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
  fi
  SAMPLER_PID=""
  rm -rf "$MORPHSERVE_LOCAL_TMP" /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

for qps in ${QPS_LIST}; do
  kairos_check_shared_storage
  qtag="qps$(echo "${qps}" | tr '.' '_')"
  echo "== [Vanilla vLLM-Omni 8-GPU] suite=${SUITE_PATH} backend=${BACKEND} offered_qps=${qps}"
  python3 -m morphserve.bench.run_vllm_omni_baseline_8gpu \
    --suite "${SUITE_PATH}" \
    --model-dir "${BAGEL_DIR}" \
    --bench-root "${BENCH_DIR}" \
    --num-gpus "${NUM_GPUS}" \
    --offered-qps "${qps}" \
    --backend "${BACKEND}" \
    --output "${OUT_BASE}/vanilla_vllm_omni_${qtag}.json"
done

echo "== Vanilla vLLM-Omni 8-GPU sweep finished: ${OUT_BASE}"
