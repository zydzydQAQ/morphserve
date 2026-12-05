#!/usr/bin/env bash
set -euo pipefail

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waved-e1d49e5"
export KAIROS_RUN_ID="waved_b1a_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="805"
export KAIROS_MAX_PERCENT="80"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
mkdir -p "$TMPDIR" "/tmp/waved"

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
if [ ! -f "${MODEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVED-B1A] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${BUILD} KAIROS_BUILD=${KAIROS_BUILD} RUN_DIR=${RUN_DIR}"
echo "HF_HOME=${HF_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} XDG_CACHE_HOME=${XDG_CACHE_HOME} TMPDIR=${TMPDIR}"
echo "MODEL=${MODEL_DIR} BENCH_DIR=${BENCH_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env.py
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

python3 -m py_compile /tmp/waved/verify_env.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${MODEL_DIR}"

python3 /tmp/waved/verify_env.py \
  "${BUILD}/BUILD_INFO.json" \
  "${RUN_DIR}/runtime-facts.json" \
  "e1d49e5"

mkdir -p "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b1a_q020_3seed"
cp "${RUN_DIR}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b1a_q020_3seed/BUILD_INFO.json"
cp "${RUN_DIR}/runtime-facts.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b1a_q020_3seed/runtime-facts.json"
mkdir -p "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b1a_guard_ablation"
cp "${RUN_DIR}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b1a_guard_ablation/BUILD_INFO.json"
cp "${RUN_DIR}/runtime-facts.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b1a_guard_ablation/runtime-facts.json"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waved/driver_waved.py
python3 -m py_compile /tmp/waved/driver_waved.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waved_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved.py \
  --job "b1a" \
  --model-dir "${MODEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-root "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5" \
  --num-gpus 8 \
  --min-steady-sessions 80
RC=$?
set -e

echo "==== [WAVED-B1A] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC} ===="
du -sh "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5" || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVED-B1A] ALL DONE rc=${RC} ===="
exit "${RC}"
