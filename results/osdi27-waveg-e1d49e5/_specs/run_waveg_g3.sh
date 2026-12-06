#!/usr/bin/env bash
set -euo pipefail

export WORLD_SIZE="${WORLD_SIZE:-2}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waveg-e1d49e5"
export KAIROS_RUN_ID="waveg_g3_16g_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="850"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
export KAIROS_DISABLE_TEE="1"

python3 - "/shared" "850" "85" <<'PY'
import subprocess, sys
root, max_used, max_pct = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = subprocess.check_output(["df", "-BG", root], text=True).splitlines()[-1].split()
used, pct = int(out[2].rstrip("G")), int(out[4].rstrip("%"))
if used > max_used or pct >= max_pct:
    raise SystemExit(f"PRE-GATE stop line breached: used={used}G pct={pct}%")
print(f"PRE-GATE storage ok: used={used}G pct={pct}%", flush=True)
PY

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

NODE_RANK="${RANK:-0}"
exec > >(tee -a "${RUN_DIR}/run_waveg_16g-node${NODE_RANK}.log") 2>&1

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waveg_16g"
export HOME="${MORPHSERVE_LOCAL_TMP}/home"
export HF_HOME="${MORPHSERVE_LOCAL_TMP}/hf_home"
export TORCH_HOME="${MORPHSERVE_LOCAL_TMP}/torch_home"
export TRITON_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/torchinductor_cache"
export XDG_CACHE_HOME="${MORPHSERVE_LOCAL_TMP}/xdg_cache"
export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "/tmp/waveg"

if [ "${NODE_RANK}" = "0" ]; then
  kairos_check_shared_storage
fi

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
echo "==== [WAVEG-16G] node_rank=${NODE_RANK} HOST=$(hostname) MASTER=${MASTER_ADDR:-unset}:${MASTER_PORT:-unset} ===="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waveg/verify_env_16g.py
import json, os, socket, subprocess, sys
from pathlib import Path

build_info_path = Path(sys.argv[1])
runtime_facts_path = Path(sys.argv[2])
expected_short = sys.argv[3]
expected_commit = sys.argv[4]

b = json.loads(build_info_path.read_text(encoding="utf-8"))
if b.get("short_commit") != expected_short or b.get("commit") != expected_commit:
    raise SystemExit(f"BUILD_INFO mismatch: got {b.get('short_commit')}/{b.get('commit')}")
print(f"BUILD_INFO_VERIFIED node_rank={os.environ.get('RANK','0')} short_commit={b['short_commit']}", flush=True)

for k in ("MORPHSERVE_LOCAL_TMP", "HF_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"):
    v = os.environ.get(k, "")
    if not v or not v.startswith("/tmp/morphserve-waveg") or v.startswith("/shared"):
        raise SystemExit(f"Unsafe cache/tmp path {k}={v!r}")

rf = json.loads(runtime_facts_path.read_text(encoding="utf-8"))
smi_live = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader"],
    text=True,
).strip().splitlines()
rf["hostname"] = socket.gethostname()
rf["pod_env"] = {
    k: os.environ[k]
    for k in ("HOSTNAME", "NODE_NAME", "MY_NODE_NAME", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "NCCL_IB_DISABLE", "KAIROS_RUN_ID", "KAIROS_BUILD")
    if k in os.environ
}
rf["initial_gpu_snapshot"] = smi_live
tmp_rf = runtime_facts_path.with_name(f".{runtime_facts_path.name}.tmp.{os.getpid()}")
tmp_rf.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp_rf, runtime_facts_path)
print(f"RUNTIME_FACTS_AUGMENTED node_rank={os.environ.get('RANK','0')} host={rf['hostname']} gpus={len(smi_live)}", flush=True)
PYEOF

mkdir -p "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls"
RF_PATH="/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls/runtime-facts-node${NODE_RANK}.json"
python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RF_PATH}" --model-dir "bagel=${BAGEL_DIR}"
python3 /tmp/waveg/verify_env_16g.py \
  "${BUILD}/BUILD_INFO.json" "${RF_PATH}" "e1d49e5" "e1d49e567ae25c1a89493b58d50de3c75333349a"

if [ "${NODE_RANK}" = "0" ]; then
  cp "${BUILD}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls/.BUILD_INFO.json.tmp.$$"
  mv -f "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls/.BUILD_INFO.json.tmp.$$" "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls/BUILD_INFO.json"
fi

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waveg/driver_waveg_16g.py
python3 -m py_compile /tmp/waveg/driver_waveg_16g.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_m25_* /tmp/ms_waveg_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waveg/driver_waveg_16g.py \
  --model-dir "${BAGEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-dir "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls" \
  --gpus-per-node 8 \
  --qps 1.60
RC=$?
set -e

if [ "${NODE_RANK}" = "0" ]; then
  du -sh "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g3_multinode_16g_q160_guard_controls" "${RUN_DIR}" 2>/dev/null || true
  df -h /shared || true
  kairos_check_shared_storage
fi
echo "==== [WAVEG-16G] DONE node_rank=${NODE_RANK} rc=${RC} ===="
exit "${RC}"
