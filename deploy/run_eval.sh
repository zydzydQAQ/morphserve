#!/usr/bin/env bash
# Unified launcher for OSDI '27 evaluation runners (`bagel`, `internvl_u`, `multinode`, `vllm_omni`).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"
TARGET="${1:-bagel}"
shift || true

if [[ ! -f "${OUT_DIR}/lib/libcrossfade_control.so" || ! -f "${OUT_DIR}/lib/libcrossfade_runtime.so" ]]; then
  OUT_DIR="${OUT_DIR}" BUILD_TESTS=0 bash "${ROOT_DIR}/deploy/build.sh"
fi

export CROSSFADE_BUILD_DIR="${OUT_DIR}"
export PYTHONPATH="${ROOT_DIR}/python:${ROOT_DIR}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

case "${TARGET}" in
  bagel)       exec python3 -m eval.runners.run_bagel "$@" ;;
  internvl_u)  exec python3 -m eval.runners.run_internvl_u "$@" ;;
  multinode)   exec python3 -m eval.runners.run_multinode "$@" ;;
  vllm_omni)   exec python3 -m eval.runners.run_vllm_omni_baseline "$@" ;;
  *)
    echo "Usage: deploy/run_eval.sh {bagel|internvl_u|multinode|vllm_omni} [runner args...]" >&2
    exit 2
    ;;
esac
