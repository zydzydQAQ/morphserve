#!/usr/bin/env bash
# Stage repository sources, build Crossfade C++17 libraries, and compile vendored
# upstream `ovg-project/kvcached` CUDA VMM extension (`kvcached._C`) inside container /tmp.
# Invoked by kairos_common.sh during lazy cluster build with SRC_DIR, BUILD_TMP, INSTALL_TMP.
set -euo pipefail

: "${SRC_DIR:?SRC_DIR must be set}"
: "${INSTALL_TMP:?INSTALL_TMP must be set}"

mkdir -p "${INSTALL_TMP}"
for item in python cpp tests eval baselines third_party tools deploy docs pyproject.toml CMakeLists.txt README.md; do
  if [ -e "${SRC_DIR}/${item}" ]; then
    cp -r --no-preserve=all "${SRC_DIR}/${item}" "${INSTALL_TMP}/${item}"
  fi
done

# 1. Build Crossfade v2 dual C++17 libraries (`libcrossfade_control.so`, `libcrossfade_runtime.so`).
OUT_DIR="${INSTALL_TMP}/build" bash "${INSTALL_TMP}/deploy/build.sh"

# 2. Build unmodified vendored upstream `ovg-project/kvcached` CUDA VMM extension (`kvcached._C`).
KVC_DIR="${INSTALL_TMP}/third_party/kvcached"
if [ -f "${KVC_DIR}/setup.py" ]; then
  echo "== Building upstream ovg-project/kvcached (kvcached._C) =="
  KVC_BUILD_TMP="${BUILD_TMP:-/tmp}/kvcached_ext_tmp"
  rm -rf "${KVC_BUILD_TMP}"
  mkdir -p "${KVC_BUILD_TMP}"
  (
    cd "${KVC_DIR}"
    export LIBRARY_PATH="/usr/local/cuda/lib64/stubs:/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}"
    export MAX_JOBS="${MAX_JOBS:-4}"
    python3 setup.py build_ext --inplace --build-temp="${KVC_BUILD_TMP}"
    rm -rf "${KVC_DIR}/build"
  )
  rm -rf "${KVC_BUILD_TMP}"
  ls -lh "${KVC_DIR}/kvcached/"_C*.so
fi
