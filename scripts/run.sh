#!/usr/bin/env bash
# Unified launcher for OSDI '27 evaluation CLI (`python3 -m bench.cli`).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"

if ! ls "${OUT_DIR}"/lib/_control*.so >/dev/null 2>&1 || ! ls "${OUT_DIR}"/lib/_vmm*.so >/dev/null 2>&1; then
  OUT_DIR="${OUT_DIR}" BUILD_TESTS=0 bash "${ROOT_DIR}/scripts/build.sh"
fi

export CROSSFADE_BUILD_DIR="${OUT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

exec python3 -m bench.cli "$@"
