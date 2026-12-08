#!/usr/bin/env bash
# Unified CI & local verification gate: build C++17 libraries, run C++ tests, run Python pytest suite.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"

OUT_DIR="${OUT_DIR}" bash "${ROOT_DIR}/deploy/build.sh"
"${OUT_DIR}/bin/test_control"
"${OUT_DIR}/bin/test_runtime"

export CROSSFADE_BUILD_DIR="${OUT_DIR}"
export PYTHONPATH="${ROOT_DIR}/python:${ROOT_DIR}:${PYTHONPATH:-}"
python3 -m pytest -v "${ROOT_DIR}/tests/python"
