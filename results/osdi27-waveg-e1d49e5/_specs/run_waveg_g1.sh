#!/usr/bin/env bash
set -euo pipefail

python3 - "/shared" "850" "85" <<'PY'
import subprocess, sys
root, max_used, max_pct = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = subprocess.check_output(["df", "-BG", root], text=True).splitlines()[-1].split()
used, pct = int(out[2].rstrip("G")), int(out[4].rstrip("%"))
if used > max_used or pct >= max_pct:
    raise SystemExit(f"PRE-GATE stop line breached: used={used}G pct={pct}%")
print(f"PRE-GATE storage ok: used={used}G pct={pct}%", flush=True)
PY

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waveg-e1d49e5"
export KAIROS_RUN_ID="waveg_g1_35g_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="850"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waveg_g1"
export HOME="${MORPHSERVE_LOCAL_TMP}/home"
export HF_HOME="${MORPHSERVE_LOCAL_TMP}/hf_home"
export TORCH_HOME="${MORPHSERVE_LOCAL_TMP}/torch_home"
export TRITON_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/torchinductor_cache"
export XDG_CACHE_HOME="${MORPHSERVE_LOCAL_TMP}/xdg_cache"
export MPLCONFIGDIR="${MORPHSERVE_LOCAL_TMP}/matplotlib"
export CUDA_CACHE_PATH="${MORPHSERVE_LOCAL_TMP}/nv_compute_cache"
export TORCH_EXTENSIONS_DIR="${MORPHSERVE_LOCAL_TMP}/torch_extensions"
export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/waveg"

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
echo "==== [WAVEG-G1] HOST=$(hostname) BUILD=${BUILD} RUN_DIR=${RUN_DIR} ===="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waveg/verify_env_g1.py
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

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" --model-dir "bagel=${MODEL_DIR}"
python3 /tmp/waveg/verify_env_g1.py \
  "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/runtime-facts.json" "e1d49e5" "e1d49e567ae25c1a89493b58d50de3c75333349a"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waveg/driver_waveg_8g.py
python3 -m py_compile /tmp/waveg/driver_waveg_8g.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waveg_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waveg/driver_waveg_8g.py \
  --job "g1" \
  --model-dir "${MODEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-root "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5" \
  --run-dir "${RUN_DIR}" \
  --run-id "${KAIROS_RUN_ID}" \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --max-used-gib 850 \
  --max-pct 85
RC=$?
set -e

du -sh "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5/g1_bagel35g_q080_guard_controls" "${RUN_DIR}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEG-G1] DONE rc=${RC} ===="
exit "${RC}"
