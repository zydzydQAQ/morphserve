#!/usr/bin/env bash
set -euo pipefail

# Zero-write read-only storage stop-line pre-gate BEFORE sourcing morphserve_common.sh (which creates RUN_DIR/tee log).
python3 - "/shared" "850" "85" <<'PY'
import subprocess, sys
root, max_used, max_pct = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = subprocess.check_output(["df", "-BG", root], text=True).splitlines()[-1].split()
used = int(out[2].rstrip("G"))
pct = int(out[4].rstrip("%"))
if used > max_used or pct >= max_pct:
    raise SystemExit(
        f"PRE-GATE shared storage stop line reached on {root}: used={used}G pct={pct}% "
        f"(limit <= {max_used}G and < {max_pct}%) — aborting with 0 bytes written"
    )
print(f"PRE-GATE shared storage ok on {root}: used={used}G pct={pct}%", flush=True)
PY

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-wavef-e1d49e5"
export KAIROS_RUN_ID="wavef_f2_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="850"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

# Pin ALL ephemeral caches AND HOME strictly inside /tmp/morphserve-wavef_f2 (NEVER under /shared)
export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-wavef_f2"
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
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/wavef"

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
if [ ! -f "${MODEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVEF-F2] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${BUILD} KAIROS_BUILD=${KAIROS_BUILD} RUN_DIR=${RUN_DIR}"
echo "HOME=${HOME} HF_HOME=${HF_HOME} TORCH_HOME=${TORCH_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} XDG_CACHE_HOME=${XDG_CACHE_HOME} CUDA_CACHE_PATH=${CUDA_CACHE_PATH} TMPDIR=${TMPDIR}"
echo "MODEL=${MODEL_DIR} BENCH_DIR=${BENCH_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/wavef/verify_env_f2.py
import json, os, socket, subprocess, sys
from pathlib import Path

build_info_path = Path(sys.argv[1])
runtime_facts_path = Path(sys.argv[2])
expected_short = sys.argv[3]
expected_commit = sys.argv[4]

b = json.loads(build_info_path.read_text(encoding="utf-8"))
if b.get("short_commit") != expected_short or b.get("commit") != expected_commit:
    raise SystemExit(
        f"BUILD_INFO mismatch: got {b.get('short_commit')}/{b.get('commit')} "
        f"expected {expected_short}/{expected_commit}"
    )
print(
    f"BUILD_INFO_VERIFIED short_commit={b['short_commit']} "
    f"commit={b['commit']} built_utc={b['built_utc']}",
    flush=True,
)

REQUIRED_TMP_VARS = (
    "MORPHSERVE_LOCAL_TMP",
    "HOME",
    "HF_HOME",
    "TORCH_HOME",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "XDG_CACHE_HOME",
    "MPLCONFIGDIR",
    "CUDA_CACHE_PATH",
    "TORCH_EXTENSIONS_DIR",
    "TMPDIR",
)
for k in REQUIRED_TMP_VARS:
    v = os.environ.get(k, "")
    if not v or not v.startswith("/tmp/morphserve-wavef_") or v.startswith("/shared"):
        raise SystemExit(f"Unsafe cache/tmp path {k}={v!r}: must stay under /tmp/morphserve-wavef_*")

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
tmp_rf = runtime_facts_path.with_name(f".{runtime_facts_path.name}.tmp.{os.getpid()}")
tmp_rf.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(tmp_rf, runtime_facts_path)
print(f"RUNTIME_FACTS_AUGMENTED host={rf['hostname']} gpus={len(smi_live)}", flush=True)
PYEOF

python3 -m py_compile /tmp/wavef/verify_env_f2.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${MODEL_DIR}"

python3 /tmp/wavef/verify_env_f2.py \
  "${BUILD}/BUILD_INFO.json" \
  "${RUN_DIR}/runtime-facts.json" \
  "e1d49e5" \
  "e1d49e567ae25c1a89493b58d50de3c75333349a"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/wavef/driver_wavef.py
python3 -m py_compile /tmp/wavef/driver_wavef.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" "/tmp/morphserve-${KAIROS_RUN_ID}" /tmp/ms_wavef_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/wavef/driver_wavef.py \
  --job "f2" \
  --model-dir "${MODEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-root "/shared/output/MORPHSERVE/osdi27-wavef-e1d49e5" \
  --run-dir "${RUN_DIR}" \
  --run-id "${KAIROS_RUN_ID}" \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --max-used-gib 850 \
  --max-pct 85 \
  --resume
RC=$?
set -e

echo "==== [WAVEF-F2] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC} ===="
du -sh "/shared/output/MORPHSERVE/osdi27-wavef-e1d49e5/f2_q080_guard_on_samenode" "/shared/output/MORPHSERVE/osdi27-wavef-e1d49e5/f2_q110_3x2_samenode" "${RUN_DIR}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEF-F2] ALL DONE rc=${RC} ===="
exit "${RC}"
