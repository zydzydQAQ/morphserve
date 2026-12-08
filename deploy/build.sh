#!/usr/bin/env bash
# Zero-dependency offline build for `libcrossfade_control.so`, `libcrossfade_runtime.so`, and C++ tests.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"
CXX_BIN="${CXX:-g++}"
CXXFLAGS=(-std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -fPIC -pthread)

mkdir -p "${OUT_DIR}/lib" "${OUT_DIR}/bin"
OBJ_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crossfade_objs.XXXXXX")"
trap 'rm -rf "${OBJ_DIR}"' EXIT

compile_so() {
  local name="$1"; shift
  local inc_dir="$1"; shift
  local link_extra="$1"; shift
  local objs=()
  for src in "$@"; do
    local obj="${OBJ_DIR}/${name}_$(basename "${src}" .cc).o"
    "${CXX_BIN}" "${CXXFLAGS[@]}" -I"${inc_dir}" -c "${ROOT_DIR}/${src}" -o "${obj}"
    objs+=("${obj}")
  done
  # shellcheck disable=SC2086
  "${CXX_BIN}" "${CXXFLAGS[@]}" -shared "${objs[@]}" -o "${OUT_DIR}/lib/lib${name}.so" ${link_extra}
}

compile_so crossfade_control "${ROOT_DIR}/cpp/control" "" \
  cpp/control/topology_atlas.cc \
  cpp/control/cluster_router.cc \
  cpp/control/gpu_wait_queue.cc \
  cpp/control/edf_scheduler.cc \
  cpp/control/control_c_api.cc

compile_so crossfade_runtime "${ROOT_DIR}/cpp/runtime" "-ldl" \
  cpp/runtime/cuda_driver.cc \
  cpp/runtime/numa_mirror.cc \
  cpp/runtime/peer_transport.cc \
  cpp/runtime/page_backend.cc \
  cpp/runtime/tripool_vmm.cc \
  cpp/runtime/runtime_c_api.cc

if [[ "${BUILD_TESTS:-1}" == "1" ]]; then
  "${CXX_BIN}" "${CXXFLAGS[@]}" -I"${ROOT_DIR}/cpp/control" -I"${ROOT_DIR}/tests/cpp" \
    "${ROOT_DIR}/tests/cpp/test_control.cc" \
    -L"${OUT_DIR}/lib" -Wl,-rpath,'$ORIGIN/../lib' -lcrossfade_control \
    -o "${OUT_DIR}/bin/test_control"
  "${CXX_BIN}" "${CXXFLAGS[@]}" -I"${ROOT_DIR}/cpp/runtime" -I"${ROOT_DIR}/tests/cpp" \
    "${ROOT_DIR}/tests/cpp/test_runtime.cc" \
    -L"${OUT_DIR}/lib" -Wl,-rpath,'$ORIGIN/../lib' -lcrossfade_runtime -ldl \
    -o "${OUT_DIR}/bin/test_runtime"
fi

echo "Built libcrossfade_control.so & libcrossfade_runtime.so -> ${OUT_DIR}/lib"
