#!/usr/bin/env bash
# Consolidation Build & Verification Gate (1x1 A100):
#   1. Lazily compiles immutable `builds/<KAIROS_BUILD>/` in container `/tmp` via `morphserve_common.sh`
#   2. Builds & runs all 4 C++17 CTest seam targets (incl. resolution-aware AR routing + Guard-5 OFF tests)
#   3. Runs full Python pytest regression suite (incl. Guard-3 layer-slack, Gamma-CV, C++ ReportAggregator CV, and router tests)
set -euo pipefail

export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/scripts/build_stage.sh\"}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

kairos_check_shared_storage

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
IVLU_DIR="${MODELS}/InternVL-U"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}" \
  --model-dir "internvlu=${IVLU_DIR}"

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_gate_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

if [ -z "${BUILD:-}" ] || [ ! -d "${BUILD}" ]; then
  echo "error: BUILD directory is unset or missing (${BUILD:-<empty>})" >&2
  exit 1
fi

PYTEST_WS="${MORPHSERVE_LOCAL_TMP}/pytest_ws"
SRC_STAGE="${CODE}/builds/.src-${KAIROS_BUILD:-}"
rm -rf "${PYTEST_WS}"
mkdir -p "${PYTEST_WS}/data"
for entry in "${BUILD}"/*; do
  [ -e "${entry}" ] || continue
  bname="$(basename "${entry}")"
  case "${bname}" in
    tests|data|build|src|cpp_src) continue ;;
  esac
  ln -sfn "${entry}" "${PYTEST_WS}/${bname}"
done
if [ -d "${SRC_STAGE}/src" ]; then
  ln -sfn "${SRC_STAGE}/src" "${PYTEST_WS}/src"
elif [ -d "${BUILD}/cpp_src" ]; then
  ln -sfn "${BUILD}/cpp_src" "${PYTEST_WS}/src"
fi
if [ -d "${SRC_STAGE}" ]; then
  for extra in include cmd CMakeLists.txt deploy results README.md pyproject.toml; do
    if [ ! -e "${PYTEST_WS}/${extra}" ] && [ -e "${SRC_STAGE}/${extra}" ]; then
      ln -sfn "${SRC_STAGE}/${extra}" "${PYTEST_WS}/${extra}"
    fi
  done
fi
if [ -d "${BENCH_DIR}" ]; then
  ln -sfn "${BENCH_DIR}" "${PYTEST_WS}/data/interleaved-bench-v1"
  if [ -d "${BENCH_DIR}/sources" ]; then
    ln -sfn "${BENCH_DIR}/sources" "${PYTEST_WS}/data/bench_sources"
  elif [ -d "${DATA}/benchmarks/bench_sources" ]; then
    ln -sfn "${DATA}/benchmarks/bench_sources" "${PYTEST_WS}/data/bench_sources"
  elif [ -d "${DATA}/benchmarks/interleaved-bench-v1/sources" ]; then
    ln -sfn "${DATA}/benchmarks/interleaved-bench-v1/sources" "${PYTEST_WS}/data/bench_sources"
  fi
fi
if [ -d "${BUILD}/tests" ]; then
  cp -R "${BUILD}/tests" "${PYTEST_WS}/tests"
elif [ -d "${SRC_STAGE}/tests" ]; then
  cp -R "${SRC_STAGE}/tests" "${PYTEST_WS}/tests"
else
  echo "error: tests directory not found in ${BUILD}/tests or ${SRC_STAGE}/tests" >&2
  exit 1
fi
chmod -R u+rwX "${PYTEST_WS}/tests"

# Step 1: Native C++17 CTest (4 seam targets)
CTEST_TARGETS=(
  test_tripool_vmm
  test_runtime_transport
  test_control_engine
  test_c_api
)
echo "== [Consolidation Gate / Step 1] Building & running 4 C++17 CTest seam targets"
CTEST_BUILD="${MORPHSERVE_LOCAL_TMP}/ctest_build"
rm -rf "${CTEST_BUILD}"
if command -v cmake >/dev/null 2>&1 && command -v ctest >/dev/null 2>&1 && \
   [ -f "${PYTEST_WS}/CMakeLists.txt" ] && [ -f "${PYTEST_WS}/src/morphserve/c_api.cpp" ]; then
  cmake -S "${PYTEST_WS}" -B "${CTEST_BUILD}" -DMORPHSERVE_BUILD_TESTS=ON \
    2>&1 | tee "${RUN_DIR}/ctest-gate.txt"
  cmake --build "${CTEST_BUILD}" --target "${CTEST_TARGETS[@]}" \
    -j"$(nproc 2>/dev/null || echo 4)" 2>&1 | tee -a "${RUN_DIR}/ctest-gate.txt"
  ctest --test-dir "${CTEST_BUILD}" --output-on-failure 2>&1 | tee -a "${RUN_DIR}/ctest-gate.txt"
else
  mkdir -p "${CTEST_BUILD}"
  CXX_BIN="${CXX:-g++}"
  for tgt in "${CTEST_TARGETS[@]}"; do
    "${CXX_BIN}" -std=c++17 -O2 -Wall -Wextra -Wpedantic -pthread \
      -I"${PYTEST_WS}/include" -I"${PYTEST_WS}/deploy/kairos/deps/nlohmann3.11.3" \
      "${PYTEST_WS}/tests/cpp/${tgt}.cpp" \
      -L"${BUILD}/lib" -Wl,-rpath,"${BUILD}/lib" -lmorphserve_core -ldl \
      -o "${CTEST_BUILD}/${tgt}" 2>&1 | tee -a "${RUN_DIR}/ctest-gate.txt"
    "${CTEST_BUILD}/${tgt}" 2>&1 | tee -a "${RUN_DIR}/ctest-gate.txt"
  done
fi

# Step 2: Full Python pytest regression suite
echo "== [Consolidation Gate / Step 2] Running full Python pytest suite"
(
  cd "${PYTEST_WS}"
  if [ -n "${PYTEST_FAST_TARGETS:-}" ]; then
    echo "== [Consolidation Gate / Step 2a] Fail-fast targeted pytest: ${PYTEST_FAST_TARGETS}"
    PYTHONUNBUFFERED=1 python3 -u -m pytest -vv ${PYTEST_FAST_TARGETS} 2>&1 | tee "${RUN_DIR}/pytest-fast.txt"
  fi
  PYTHONUNBUFFERED=1 python3 -u -m pytest -q tests/python 2>&1 | tee "${RUN_DIR}/pytest-gate.txt"
)

cp -f "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/BUILD_INFO.json"
kairos_check_shared_storage
echo "== Consolidation 1x1 compile+test gate PASSED: build=${KAIROS_BUILD} run_dir=${RUN_DIR}"
