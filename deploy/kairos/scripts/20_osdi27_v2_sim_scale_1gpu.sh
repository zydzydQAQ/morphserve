#!/usr/bin/env bash
# OSDI '27 Interleaved-Bench v2 Job SIM (1x1 GPU / fast C++17 sweep):
#   Runs calibrated C++17 `morphserve-sim` (64-GPU & H100-80GB scaling + zero-fitting MAPE)
#   strictly against unified single-SHA `stage1-gate`, `r2m`, `r2e`, and `r2a` reports.
set -euo pipefail

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

kairos_check_shared_storage

BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
R1_DIR="${MORPHSERVE_R1_DIR:?MORPHSERVE_R1_DIR must point to unified SHA Stage-1 run dir}"
R2M_DIR="${MORPHSERVE_R2M_DIR:-}"
R2E_DIR="${MORPHSERVE_R2E_DIR:-}"
R2A_DIR="${MORPHSERVE_R2A_DIR:-}"
R3_DIR="${MORPHSERVE_R3_DIR:-}"

SIM_STAGE="${MORPHSERVE_LOCAL_TMP}/sim_results_stage"
rm -rf "${SIM_STAGE}"
mkdir -p "${SIM_STAGE}/hardware-profile" "${SIM_STAGE}/osdi27-v2/stage1-gate"

# Copy reusable hardware-profile anchors from build results
cp -R "${BUILD}/results/hardware-profile/." "${SIM_STAGE}/hardware-profile/"

# Overlay unified-SHA Stage-1 M1/M3/M4 reports & vmm-bench
for sub in module1 module3 module4; do
  if [ -d "${R1_DIR}/${sub}" ]; then
    mkdir -p "${SIM_STAGE}/osdi27-v2/stage1-gate/${sub}"
    cp -f "${R1_DIR}/${sub}/"*.json "${SIM_STAGE}/osdi27-v2/stage1-gate/${sub}/"
  fi
done
if [ -f "${R1_DIR}/vmm-bench.json" ]; then
  mkdir -p "${SIM_STAGE}/hardware-profile/vmm-microbench"
  cp -f "${R1_DIR}/vmm-bench.json" "${SIM_STAGE}/hardware-profile/vmm-microbench/vmm-bench.json"
fi

# Overlay unified-SHA M2 dual-path report & R3 fabric report if provided
if [ -n "${R2M_DIR}" ] && [ -f "${R2M_DIR}/module2-report.json" ]; then
  mkdir -p "${SIM_STAGE}/hardware-profile/module2-pcie-numa"
  cp -f "${R2M_DIR}/module2-report.json" "${SIM_STAGE}/hardware-profile/module2-pcie-numa/module2-report.json"
fi
if [ -n "${R3_DIR}" ] && [ -f "${R3_DIR}/m25-multinode-2x8-report.json" ]; then
  mkdir -p "${SIM_STAGE}/hardware-profile/multinode-2x8-net"
  cp -f "${R3_DIR}/m25-multinode-2x8-report.json" "${SIM_STAGE}/hardware-profile/multinode-2x8-net/m25-multinode-2x8-report.json"
fi

# Merge live R2e + R2a QPS sweeps into one `--real-report` file for zero-fitting MAPE evaluation
MERGED_REAL="${MORPHSERVE_LOCAL_TMP}/merged_real_report.json"
python3 - "${MERGED_REAL}" "${R2E_DIR}" "${R2A_DIR}" <<'PY'
import json
from pathlib import Path
import sys

out_path = Path(sys.argv[1])
r2e_dir = Path(sys.argv[2]) if sys.argv[2] else None
r2a_dir = Path(sys.argv[3]) if sys.argv[3] else None

rows = []
seen = set()
for cand in [
    (r2a_dir / "m23-suite-a-report.json") if r2a_dir else None,
    (r2e_dir / "m23-lowqps-slo-report.json") if r2e_dir else None,
]:
    if cand and cand.is_file():
        d = json.loads(cand.read_text(encoding="utf-8"))
        for r in d.get("qps_sweep", []):
            key = (str(r.get("policy_name")), round(float(r.get("offered_qps", 0.0)), 3))
            if key not in seen:
                seen.add(key)
                rows.append(r)

out_path.write_text(json.dumps({"qps_sweep": rows}, indent=2) + "\n", encoding="utf-8")
print(f"[sim] merged {len(rows)} live real-run points into {out_path}", flush=True)
PY

echo "== Running C++17 morphserve-sim on build=${KAIROS_BUILD}"
"${MORPHSERVE_BIN_DIR}/morphserve-sim" \
  --output-dir "${RUN_DIR}" \
  --real-report "${MERGED_REAL}" \
  --results-dir "${SIM_STAGE}" \
  --bench-root "${BENCH_DIR}"

kairos_check_shared_storage
echo "== OSDI '27 Interleaved-Bench v2 Job SIM completed cleanly: ${RUN_DIR}"
