#!/usr/bin/env bash
# OSDI '27 R1 Review-Loop Wave-A 1x1 A100 Verification Gate:
#   (a) Build & pass 100% of C++17 CTest (4 seam targets) + Python pytest suite
#   (b) Active weight-morphing bit-exactness verification (35 GiB BAGEL + 12 GiB InternVL-U:
#       forced Drop-Clean eviction to alpha=0.0 + H2D reload vs alpha=1.0 ref -> SSIM==1.0000, 0 drift)
#   (c) Direct uncoalesced B=1 vs coalesced B=2 layer_chunk vs step_preemptive vs step_preemptive_whole_turn
#       2-AR anti-phase ping-pong microbenchmark
#   (d) Direct 2 MiB 28-layer cold-map latency + CUDA-Graph VMM fast-path TPOT overhead (+X.XX ms)
#   (e) Native 40 GB lazy NumaMemfdMirror SHM footprint (512px + 1024px) + pinned-DMA on-demand materialization
set -euo pipefail

export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/scripts/build_stage.sh\"}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

_enforce_shared_under_80pct() {
  local shared_root="${KAIROS_SHARED_ROOT:-/shared}"
  local used_pct
  used_pct=$(df -P "${shared_root}" | awk 'NR==2 {for (i=1; i<=NF; i++) if ($i ~ /^[0-9]+%$/) {sub("%", "", $i); print $i; exit}}')
  if [ -z "${used_pct}" ] || [ "${used_pct}" -ge 80 ]; then
    echo "error: ${shared_root} usage ${used_pct:-unknown}% >= 80% gate; stopping immediately" >&2
    exit 1
  fi
  kairos_check_shared_storage
}

_enforce_shared_under_80pct

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
IVLU_DIR="${MODELS}/InternVL-U"
VENDOR_DIR="${DATA}/vendor/internvlu_pkg"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v1}"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}" \
  --model-dir "internvlu=${IVLU_DIR}"

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_r1_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

# Prepare isolated test workspace (matching 16_osdi27_stage1_1gpu_gate.sh)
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

# (a.1) Native C++17 CTest (4 seam targets)
CTEST_TARGETS=(
  test_tripool_vmm
  test_runtime_transport
  test_control_engine
  test_c_api
)
echo "== [Wave-A / Step a.1] Running 4 C++17 CTest seam targets"
CTEST_BUILD="${MORPHSERVE_LOCAL_TMP}/ctest_build"
rm -rf "${CTEST_BUILD}"
if command -v cmake >/dev/null 2>&1 && command -v ctest >/dev/null 2>&1 && \
   [ -f "${PYTEST_WS}/CMakeLists.txt" ] && [ -f "${PYTEST_WS}/src/morphserve/c_api.cpp" ]; then
  cmake -S "${PYTEST_WS}" -B "${CTEST_BUILD}" -DMORPHSERVE_BUILD_TESTS=ON \
    2>&1 | tee "${RUN_DIR}/ctest-r1.txt"
  cmake --build "${CTEST_BUILD}" --target "${CTEST_TARGETS[@]}" \
    -j"$(nproc 2>/dev/null || echo 4)" 2>&1 | tee -a "${RUN_DIR}/ctest-r1.txt"
  ctest --test-dir "${CTEST_BUILD}" --output-on-failure 2>&1 | tee -a "${RUN_DIR}/ctest-r1.txt"
else
  mkdir -p "${CTEST_BUILD}"
  CXX_BIN="${CXX:-g++}"
  for tgt in "${CTEST_TARGETS[@]}"; do
    "${CXX_BIN}" -std=c++17 -O2 -Wall -Wextra -Wpedantic -pthread \
      -I"${PYTEST_WS}/include" -I"${PYTEST_WS}/deploy/kairos/deps/nlohmann3.11.3" \
      "${PYTEST_WS}/tests/cpp/${tgt}.cpp" \
      -L"${BUILD}/lib" -Wl,-rpath,"${BUILD}/lib" -lmorphserve_core -ldl \
      -o "${CTEST_BUILD}/${tgt}"
  done
  (
    cd "${PYTEST_WS}"
    for tgt in "${CTEST_TARGETS[@]}"; do
      "${CTEST_BUILD}/${tgt}"
    done
    echo "100% tests passed, 0 tests failed out of ${#CTEST_TARGETS[@]}"
  ) 2>&1 | tee "${RUN_DIR}/ctest-r1.txt"
fi

# (a.2) Full Python pytest suite
echo "== [Wave-A / Step a.2] Running full Python pytest suite"
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v \
  --rootdir="${PYTEST_WS}" \
  -o "cache_dir=${MORPHSERVE_LOCAL_TMP}/pytest_cache" \
  "${PYTEST_WS}/tests" 2>&1 | tee "${RUN_DIR}/pytest-r1.txt"

_enforce_shared_under_80pct

# (b) Active weight-morphing bit-exactness verification (35 GiB BAGEL + 12 GiB InternVL-U)
echo "== [Wave-A / Step b] Active weight-morphing bit-exactness (35 GiB BAGEL + 12 GiB InternVL-U)"
python3 -m morphserve.bench.probe_osdi27_r1_fixes \
  --mode morph-exactness \
  --bagel-dir "${BAGEL_DIR}" \
  --ivlu-dir "${IVLU_DIR}" \
  --vendor-dir "${VENDOR_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --steps 12 \
  --output-json "${RUN_DIR}/r1-morph-exactness.json"

# (c) Uncoalesced B=1 vs coalesced B=2 layer_chunk vs step_preemptive vs step_preemptive_whole_turn
echo "== [Wave-A / Step c] Anti-phase 2-AR coalescing & whole-turn preemption microbenchmark"
python3 -m morphserve.bench.probe_osdi27_r1_fixes \
  --mode coalesce-pingpong \
  --bagel-dir "${BAGEL_DIR}" \
  --steps 20 \
  --output-json "${RUN_DIR}/r1-coalesce-pingpong.json"

# (d) Direct 2 MiB 28-layer cold-map latency + CUDA-Graph VMM fast-path TPOT overhead
echo "== [Wave-A / Step d] 2 MiB 28-layer cold-map + CUDA-Graph VMM fast-path TPOT overhead"
python3 -m morphserve.bench.probe_osdi27_r1_fixes \
  --mode vmm-cudagraph-overhead \
  --bagel-dir "${BAGEL_DIR}" \
  --ctx-len 1024 \
  --output-json "${RUN_DIR}/r1-vmm-cudagraph-overhead.json"

# (e) Native 40 GB lazy NumaMemfdMirror SHM footprint + on-demand materialization exactness
echo "== [Wave-A / Step e] Native 40 GB lazy NumaMemfdMirror SHM footprint + on-demand materialization"
python3 -m morphserve.bench.probe_osdi27_r1_fixes \
  --mode lazy-mirror-shm \
  --bagel-dir "${BAGEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --steps 4 \
  --output-json "${RUN_DIR}/r1-lazy-mirror-shm.json"

# Consolidate Wave-A gate summary
python3 - "${RUN_DIR}" <<'PY'
import json
from pathlib import Path
import sys

run_dir = Path(sys.argv[1])
probes = {
    "morph_exactness": json.loads((run_dir / "r1-morph-exactness.json").read_text(encoding="utf-8")),
    "coalesce_pingpong": json.loads((run_dir / "r1-coalesce-pingpong.json").read_text(encoding="utf-8")),
    "vmm_cudagraph_overhead": json.loads((run_dir / "r1-vmm-cudagraph-overhead.json").read_text(encoding="utf-8")),
    "lazy_mirror_shm": json.loads((run_dir / "r1-lazy-mirror-shm.json").read_text(encoding="utf-8")),
}
all_ok = all(p.get("status") == "ok" for p in probes.values())
summary = {
    "schema": "morphserve.r1_fixes.wave_a_gate_summary.v1",
    "status": "ok" if all_ok else "failed",
    **probes,
}
(run_dir / "r1-fixes-gate-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"[Wave-A] Consolidated summary written to {run_dir / 'r1-fixes-gate-summary.json'}", flush=True)
if not all_ok:
    raise SystemExit("error: one or more Wave-A probes reported status != ok")
PY
echo "== [Wave-A] ALL CHECKS PASSED"
