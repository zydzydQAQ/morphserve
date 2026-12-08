#!/usr/bin/env bash
# Kairos 1x1 GPU build, isolation, C++17 test, upstream baseline extension, and Python pytest gate.
set -euo pipefail

export KAIROS_PROJECT="${KAIROS_PROJECT:-MORPHSERVE}"
export KAIROS_RUN_ID="${KAIROS_RUN_ID:?set KAIROS_RUN_ID}"
export KAIROS_BUILD="${KAIROS_BUILD:?set KAIROS_BUILD}"
export KAIROS_REQUIRE_BUILD=1
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/stage_install.sh\"}"

source /shared/data/MORPHSERVE/scripts/kairos_common.sh

echo "== Environment & GPU check =="
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader || true
python3 -V
g++ --version | head -n 1

if [ -f "/shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py" ]; then
  python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
    --out "${RUN_DIR}/runtime_audit.json" || true
fi

CTRL_SO="${BUILD}/build/lib/libcrossfade_control.so"
RT_SO="${BUILD}/build/lib/libcrossfade_runtime.so"

echo "== Verify dual-library ldd isolation =="
test -f "${CTRL_SO}"
test -f "${RT_SO}"
echo "-- ldd libcrossfade_control.so --"
ldd "${CTRL_SO}"
echo "-- ldd libcrossfade_runtime.so --"
ldd "${RT_SO}"

python3 - "${CTRL_SO}" "${RT_SO}" "${BUILD}" <<'PY'
import ast
import pathlib
import subprocess
import sys

ctrl_so, rt_so, build_root = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])

ctrl_ldd = subprocess.check_output(["ldd", ctrl_so], text=True)
for forbidden in ("libcuda", "libnccl", "libnuma", "libcrossfade_runtime", "libtorch"):
    if forbidden in ctrl_ldd:
        raise SystemExit(f"CONTROL ISOLATION VIOLATION: {forbidden} found in {ctrl_so}:\n{ctrl_ldd}")

rt_ldd = subprocess.check_output(["ldd", rt_so], text=True)
for forbidden in ("libcrossfade_control", "libtorch"):
    if forbidden in rt_ldd:
        raise SystemExit(f"RUNTIME ISOLATION VIOLATION: {forbidden} found in {rt_so}:\n{rt_ldd}")

pkg_root = build_root / "python" / "crossfade"
violations = []
for py_file in sorted(pkg_root.rglob("*.py")):
    rel = py_file.relative_to(pkg_root).as_posix()
    if rel == "models/vllm_quarantine.py":
        continue
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vllm" or alias.name.startswith(("vllm.", "vllm_omni")):
                    violations.append(f"{rel}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "vllm" or node.module.startswith(("vllm.", "vllm_omni")):
                violations.append(f"{rel}:{node.lineno}: from {node.module}")
if violations:
    raise SystemExit("VLLM QUARANTINE VIOLATION:\n" + "\n".join(violations))

print("PASS: ldd dual-library isolation & vLLM AST quarantine verified.")
PY

echo "== Run C++17 control & runtime unit tests =="
"${BUILD}/build/bin/test_control"
"${BUILD}/build/bin/test_runtime"

echo "== Verify vendored upstream kvcached & TetriServe imports =="
export CROSSFADE_BUILD_DIR="${BUILD}/build"
export PYTHONPATH="${BUILD}/python:${BUILD}:${BUILD}/third_party/kvcached:${BUILD}/third_party/tetriserve:${PYTHONPATH:-}"
python3 - <<'PY'
import kvcached
import kvcached._C as kc
import kvcached.vmm_ops as kvops
from baselines.tetriserve.scheduler_bridge import TetriServeGlobalPlanner
planner = TetriServeGlobalPlanner(num_gpus=2)
print("PASS: kvcached._C loaded from", kc.__file__)
print("PASS: kvcached.vmm_ops ops present:", hasattr(kvops, "map_to_kv_tensors_with_result"))
print("PASS: TetriServe DynStepScheduler initialized:", type(planner.scheduler).__name__)
planner.close()
PY

echo "== Run Python test suite (including baseline AST isolation & offline tests) =="
# shellcheck disable=SC2086
python3 -m pytest -v ${KAIROS_PYTEST_ARGS:-} "${BUILD}/tests/python"

if [ -n "${KAIROS_EXTRA_CMD:-}" ]; then
  echo "== Run KAIROS_EXTRA_CMD =="
  export BUILD RUN_DIR
  bash -euo pipefail -c "${KAIROS_EXTRA_CMD}"
fi

echo "== PASS: test_gate_1gpu complete for KAIROS_BUILD=${KAIROS_BUILD} =="
