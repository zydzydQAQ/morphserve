#!/usr/bin/env bash
# Unified CI & local verification gate: build C++17 pybind11 extensions, verify
# strict ldd isolation & cf_alloc/cf_free export, run C++ tests, run Python pytest suite.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build}"

OUT_DIR="${OUT_DIR}" bash "${ROOT_DIR}/scripts/build.sh"

# 1. Strict bidirectional ldd isolation + PyTorch CUDAPluggableAllocator symbol check.
CTRL_SO="$(ls "${OUT_DIR}"/lib/_control*.so | head -n 1)"
VMM_SO="$(ls "${OUT_DIR}"/lib/_vmm*.so | head -n 1)"

if ldd "${CTRL_SO}" | grep -Eq 'libcuda|libnccl|libcrossfade_vmm|libdl'; then
  echo "FAIL: _control leaks VMM/CUDA/dl dependencies:" >&2
  ldd "${CTRL_SO}" >&2
  exit 1
fi
if ldd "${VMM_SO}" | grep -Eq 'libcrossfade_control|_control'; then
  echo "FAIL: _vmm leaks control-plane dependencies:" >&2
  ldd "${VMM_SO}" >&2
  exit 1
fi
nm -D --defined-only "${VMM_SO}" | grep -qw cf_alloc
nm -D --defined-only "${VMM_SO}" | grep -qw cf_free

# 2. C++17 unit & fault-injection suites.
ctest --test-dir "${OUT_DIR}" --output-on-failure

# 3. Python interface, isolation & benchmark test suites.
export CROSSFADE_BUILD_DIR="${OUT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
python3 -m pytest -v -o "cache_dir=${OUT_DIR}/.pytest_cache" "${ROOT_DIR}/tests" "$@"
