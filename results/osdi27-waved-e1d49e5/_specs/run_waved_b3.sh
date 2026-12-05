#!/usr/bin/env bash
set -euo pipefail

# Preserve platform-injected $RANK, $MASTER_ADDR, $MASTER_PORT verbatim!
export WORLD_SIZE="${WORLD_SIZE:-2}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waved-e1d49e5"
export KAIROS_RUN_ID="waved_b3_16g_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="815"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
export KAIROS_DISABLE_TEE="1"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

NODE_RANK="${RANK:-0}"
exec > >(tee -a "${RUN_DIR}/run_waved_b3-node${NODE_RANK}.log") 2>&1

# Pin ALL ephemeral caches strictly under /tmp/morphserve-waved_b3_16g_e1d49e5 (NEVER under /shared)
export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waved_b3_16g_e1d49e5"
export HF_HOME="${MORPHSERVE_LOCAL_TMP}/hf_home"
export TRITON_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/torchinductor_cache"
export XDG_CACHE_HOME="${MORPHSERVE_LOCAL_TMP}/xdg_cache"
export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "/tmp/waved"

if [ "${NODE_RANK}" = "0" ]; then
  kairos_check_shared_storage
fi

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
if [ ! -f "${BAGEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest on node_rank=${NODE_RANK}" >&2
  exit 1
fi

echo "==== [WAVED-B3] ENV CHECK node_rank=${NODE_RANK} $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) RANK=${RANK:-unset} WORLD_SIZE=${WORLD_SIZE:-unset} MASTER_ADDR=${MASTER_ADDR:-unset} MASTER_PORT=${MASTER_PORT:-unset} NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-unset}"
echo "BUILD=${BUILD} KAIROS_BUILD=${KAIROS_BUILD} RUN_DIR=${RUN_DIR} OUT_DIR=/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160"
echo "HF_HOME=${HF_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} XDG_CACHE_HOME=${XDG_CACHE_HOME} TMPDIR=${TMPDIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env_b3.py
import json, os, socket, subprocess, sys
from pathlib import Path

build_info_path = Path(sys.argv[1])
runtime_facts_path = Path(sys.argv[2])
expected_short = sys.argv[3]

b = json.loads(build_info_path.read_text(encoding="utf-8"))
if b.get("short_commit") != expected_short:
    raise SystemExit(f"BUILD_INFO mismatch: got {b.get('short_commit')} expected {expected_short}")
print(
    f"BUILD_INFO_VERIFIED node_rank={os.environ.get('RANK', '0')} "
    f"short_commit={b['short_commit']} commit={b['commit']} built_utc={b['built_utc']}",
    flush=True,
)

for k in ("HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"):
    v = os.environ.get(k, "")
    if not v or v.startswith("/shared"):
        raise SystemExit(f"Unsafe cache/tmp path {k}={v!r}: must stay under /tmp")

rf = json.loads(runtime_facts_path.read_text(encoding="utf-8"))
smi_live = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader"],
    text=True,
).strip().splitlines()
rf["hostname"] = socket.gethostname()
rf["uname"] = list(os.uname())
rf["pod_env"] = {
    k: os.environ[k]
    for k in (
        "HOSTNAME",
        "NODE_NAME",
        "MY_NODE_NAME",
        "RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "NCCL_IB_DISABLE",
        "KAIROS_RUN_ID",
        "KAIROS_BUILD",
    )
    if k in os.environ
}
rf["initial_gpu_snapshot"] = smi_live
tmp_rf = runtime_facts_path.with_name(f".{runtime_facts_path.name}.tmp.{os.getpid()}")
tmp_rf.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp_rf, runtime_facts_path)
print(
    f"RUNTIME_FACTS_AUGMENTED node_rank={os.environ.get('RANK', '0')} "
    f"host={rf['hostname']} gpus={len(smi_live)}",
    flush=True,
)
PYEOF

python3 -m py_compile /tmp/waved/verify_env_b3.py

mkdir -p "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160"
RF_PATH="/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160/runtime-facts-node${NODE_RANK}.json"
python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RF_PATH}" \
  --model-dir "bagel=${BAGEL_DIR}"

python3 /tmp/waved/verify_env_b3.py \
  "${BUILD}/BUILD_INFO.json" \
  "${RF_PATH}" \
  "e1d49e5"

if [ "${NODE_RANK}" = "0" ]; then
  cp "${BUILD}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160/.BUILD_INFO.json.tmp.$$"
  mv -f "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160/.BUILD_INFO.json.tmp.$$" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160/BUILD_INFO.json"
fi

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waved/driver_waved_b3.py
python3 -m py_compile /tmp/waved/driver_waved_b3.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_m25_* /tmp/ms_waved_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved_b3.py \
  --model-dir "${BAGEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-dir "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160" \
  --gpus-per-node 8 \
  --qps 1.60
RC=$?
set -e

if [ "${NODE_RANK}" = "0" ]; then
  echo "==== [WAVED-B3] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC} ===="
  du -sh "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b3_multinode_16g_q160" "${RUN_DIR}" || true
  df -h /shared || true
  kairos_check_shared_storage
fi
echo "==== [WAVED-B3] ALL DONE node_rank=${NODE_RANK} rc=${RC} ===="
exit "${RC}"
