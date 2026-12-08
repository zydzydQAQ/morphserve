#!/usr/bin/env bash
# Stage repository sources and build C++17 control/runtime libraries into $INSTALL_TMP.
# Invoked by kairos_common.sh during lazy cluster build with SRC_DIR, BUILD_TMP, INSTALL_TMP.
set -euo pipefail

: "${SRC_DIR:?SRC_DIR must be set}"
: "${INSTALL_TMP:?INSTALL_TMP must be set}"

mkdir -p "${INSTALL_TMP}"
for item in python cpp tests eval tools deploy docs pyproject.toml CMakeLists.txt README.md; do
  if [ -e "${SRC_DIR}/${item}" ]; then
    cp -r --no-preserve=all "${SRC_DIR}/${item}" "${INSTALL_TMP}/${item}"
  fi
done

OUT_DIR="${INSTALL_TMP}/build" bash "${INSTALL_TMP}/deploy/build.sh"
