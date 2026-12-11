#!/usr/bin/env bash
# Offline CMake + pybind11 build for C++17 Control (`_control`), VMM (`_vmm`), and C++ tests.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"
BUILD_TESTS="${BUILD_TESTS:-1}"
BUILD_PYTHON="${BUILD_PYTHON:-1}"
INSTALL_INPLACE="${INSTALL_INPLACE:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

CMAKE_ARGS=(
  -S "${ROOT_DIR}"
  -B "${OUT_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  -DCROSSFADE_BUILD_TESTS=$([[ "${BUILD_TESTS}" == "1" ]] && echo ON || echo OFF)
  -DCROSSFADE_BUILD_PYTHON=$([[ "${BUILD_PYTHON}" == "1" ]] && echo ON || echo OFF)
)

cmake "${CMAKE_ARGS[@]}"
cmake --build "${OUT_DIR}" -j "${JOBS}"

if [[ "${INSTALL_INPLACE}" == "1" && "${BUILD_PYTHON}" == "1" ]]; then
  cp -f "${OUT_DIR}"/lib/_control*.so "${OUT_DIR}"/lib/_vmm*.so "${ROOT_DIR}/runtime/"
fi

echo "Built Crossfade C++17 extensions & tests -> ${OUT_DIR}/lib"
