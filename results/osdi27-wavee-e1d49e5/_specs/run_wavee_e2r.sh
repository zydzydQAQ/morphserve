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
export KAIROS_RUN_SUBDIR="osdi27-wavee-e1d49e5"
export KAIROS_RUN_ID="wavee_e2r_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="850"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

# Pin ALL ephemeral caches AND HOME strictly inside /tmp/morphserve-wavee_e2_resume (NEVER under /shared)
export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-wavee_e2_resume"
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
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/wavee"

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
if [ ! -f "${MODEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVEE-E2_RESUME] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${BUILD} KAIROS_BUILD=${KAIROS_BUILD} RUN_DIR=${RUN_DIR}"
echo "HOME=${HOME} HF_HOME=${HF_HOME} TORCH_HOME=${TORCH_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} XDG_CACHE_HOME=${XDG_CACHE_HOME} CUDA_CACHE_PATH=${CUDA_CACHE_PATH} TMPDIR=${TMPDIR}"
echo "MODEL=${MODEL_DIR} BENCH_DIR=${BENCH_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/wavee/verify_env_e2_resume.py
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
    if not v or not v.startswith("/tmp/morphserve-wavee_") or v.startswith("/shared"):
        raise SystemExit(f"Unsafe cache/tmp path {k}={v!r}: must stay under /tmp/morphserve-wavee_*")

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

python3 -m py_compile /tmp/wavee/verify_env_e2_resume.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${MODEL_DIR}"

python3 /tmp/wavee/verify_env_e2_resume.py \
  "${BUILD}/BUILD_INFO.json" \
  "${RUN_DIR}/runtime-facts.json" \
  "e1d49e5" \
  "e1d49e567ae25c1a89493b58d50de3c75333349a"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/wavee/driver_wavee.py
python3 -m py_compile /tmp/wavee/driver_wavee.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" "/tmp/morphserve-${KAIROS_RUN_ID}" /tmp/ms_wavee_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/wavee/driver_wavee.py \
  --job "e2_resume" \
  --model-dir "${MODEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-root "/shared/output/MORPHSERVE/osdi27-wavee-e1d49e5" \
  --run-dir "${RUN_DIR}" \
  --run-id "${KAIROS_RUN_ID}" \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --max-used-gib 850 \
  --max-pct 85 \
  --resume
RC=$?
set -e

echo "==== [WAVEE-E2_RESUME] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC} ===="
du -sh "/shared/output/MORPHSERVE/osdi27-wavee-e1d49e5/e2_loo_q040" "/shared/output/MORPHSERVE/osdi27-wavee-e1d49e5/e1_guard_3x2" "${RUN_DIR}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEE-E2_RESUME] ALL DONE rc=${RC} ===="
exit "${RC}"
