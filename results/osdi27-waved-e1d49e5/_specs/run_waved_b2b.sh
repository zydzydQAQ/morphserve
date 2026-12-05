#!/usr/bin/env bash
set -euo pipefail

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waved-e1d49e5"
export KAIROS_RUN_ID="waved_b2b_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="815"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
mkdir -p "$TMPDIR" "/tmp/waved"

kairos_check_shared_storage

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
IVLU_DIR="${MODELS}/InternVL-U"
VENDOR_DIR="${DATA}/vendor/internvlu_pkg"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
if [ ! -f "${BAGEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${IVLU_DIR}/MODEL_MANIFEST.json" ] || [ ! -d "${VENDOR_DIR}/internvlu" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT, InternVL-U, internvlu_pkg, or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVED-B2B] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${BUILD} KAIROS_BUILD=${KAIROS_BUILD} RUN_DIR=${RUN_DIR}"
echo "HF_HOME=${HF_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} XDG_CACHE_HOME=${XDG_CACHE_HOME} TMPDIR=${TMPDIR}"
echo "BAGEL=${BAGEL_DIR} IVLU=${IVLU_DIR} VENDOR=${VENDOR_DIR} BENCH_DIR=${BENCH_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env_b2b.py
import json, os, socket, subprocess, sys
from pathlib import Path

build_info_path = Path(sys.argv[1])
runtime_facts_path = Path(sys.argv[2])
expected_short = sys.argv[3]

b = json.loads(build_info_path.read_text(encoding="utf-8"))
if b.get("short_commit") != expected_short:
    raise SystemExit(f"BUILD_INFO mismatch: got {b.get('short_commit')} expected {expected_short}")
print(
    f"BUILD_INFO_VERIFIED short_commit={b['short_commit']} "
    f"commit={b['commit']} built_utc={b['built_utc']}",
    flush=True,
)

rf = json.loads(runtime_facts_path.read_text(encoding="utf-8"))
smi_live = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader"],
    text=True,
).strip().splitlines()
rf["hostname"] = socket.gethostname()
rf["uname"] = list(os.uname())
rf["pod_env"] = {
    k: os.environ[k]
    for k in ("HOSTNAME", "NODE_NAME", "MY_NODE_NAME", "RANK", "WORLD_SIZE", "KAIROS_RUN_ID", "KAIROS_BUILD")
    if k in os.environ
}
rf["initial_gpu_snapshot"] = smi_live
runtime_facts_path.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"RUNTIME_FACTS_AUGMENTED host={rf['hostname']} gpus={len(smi_live)}", flush=True)
PYEOF

python3 -m py_compile /tmp/waved/verify_env_b2b.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}" \
  --model-dir "internvlu=${IVLU_DIR}"

python3 /tmp/waved/verify_env_b2b.py \
  "${BUILD}/BUILD_INFO.json" \
  "${RUN_DIR}/runtime-facts.json" \
  "e1d49e5"

mkdir -p "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_bagel35g_q080"
cp "${RUN_DIR}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_bagel35g_q080/BUILD_INFO.json"
cp "${RUN_DIR}/runtime-facts.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_bagel35g_q080/runtime-facts.json"
mkdir -p "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_internvlu_q160"
cp "${RUN_DIR}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_internvlu_q160/BUILD_INFO.json"
cp "${RUN_DIR}/runtime-facts.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_internvlu_q160/runtime-facts.json"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waved/driver_waved_b2b.py
python3 -m py_compile /tmp/waved/driver_waved_b2b.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waved_* /tmp/ms_ivlu_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved_b2b.py \
  --bagel-model-dir "${BAGEL_DIR}" \
  --ivlu-model-dir "${IVLU_DIR}" \
  --ivlu-vendor-dir "${VENDOR_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-root "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5" \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --bagel-qps 0.80 \
  --bagel-quota-mib 35840 \
  --ivlu-qps 1.60
RC=$?
set -e

echo "==== [WAVED-B2B] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC} ===="
du -sh "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_bagel35g_q080" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2b_internvlu_q160" "${RUN_DIR}" || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVED-B2B] ALL DONE rc=${RC} ===="
exit "${RC}"
