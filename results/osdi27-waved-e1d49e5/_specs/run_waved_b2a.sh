#!/usr/bin/env bash
set -euo pipefail

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waved-e1d49e5"
export KAIROS_RUN_ID="waved_b2a_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="815"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waved_b2a_e1d49e5"
export HF_HOME="${MORPHSERVE_LOCAL_TMP}/hf_home"
export TRITON_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/torchinductor_cache"
export XDG_CACHE_HOME="${MORPHSERVE_LOCAL_TMP}/xdg_cache"
export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "/tmp/waved"

kairos_check_shared_storage

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
if [ ! -f "${BAGEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/suites/phase_shift_360s.json" ]; then
  echo "error: missing BAGEL-7B-MoT, Interleaved-Bench v2 manifest, or suites/phase_shift_360s.json" >&2
  exit 1
fi

echo "==== [WAVED-B2A] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${BUILD} KAIROS_BUILD=${KAIROS_BUILD} RUN_DIR=${RUN_DIR}"
echo "HF_HOME=${HF_HOME} TRITON_CACHE_DIR=${TRITON_CACHE_DIR} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR} XDG_CACHE_HOME=${XDG_CACHE_HOME} TMPDIR=${TMPDIR}"
echo "BAGEL=${BAGEL_DIR} BENCH_DIR=${BENCH_DIR} OUT_DIR=/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2a_fig7_skew_phaseshift"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env_b2a.py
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
    for k in ("HOSTNAME", "NODE_NAME", "MY_NODE_NAME", "RANK", "WORLD_SIZE", "KAIROS_RUN_ID", "KAIROS_BUILD")
    if k in os.environ
}
rf["initial_gpu_snapshot"] = smi_live
runtime_facts_path.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"RUNTIME_FACTS_AUGMENTED host={rf['hostname']} gpus={len(smi_live)}", flush=True)
PYEOF

python3 -m py_compile /tmp/waved/verify_env_b2a.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}"

python3 /tmp/waved/verify_env_b2a.py \
  "${BUILD}/BUILD_INFO.json" \
  "${RUN_DIR}/runtime-facts.json" \
  "e1d49e5"

mkdir -p "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2a_fig7_skew_phaseshift"
cp "${RUN_DIR}/BUILD_INFO.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2a_fig7_skew_phaseshift/BUILD_INFO.json"
cp "${RUN_DIR}/runtime-facts.json" "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2a_fig7_skew_phaseshift/runtime-facts.json"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waved/driver_waved_b2a.py
python3 -m py_compile /tmp/waved/driver_waved_b2a.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waved_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved_b2a.py \
  --model-dir "${BAGEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-dir "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2a_fig7_skew_phaseshift" \
  --num-gpus 8 \
  --phase-shift-qps 0.80 \
  --phase-duration-s 120.0
RC=$?
set -e

echo "==== [WAVED-B2A] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${RC} ===="
du -sh "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5/b2a_fig7_skew_phaseshift" "${RUN_DIR}" || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVED-B2A] ALL DONE rc=${RC} ===="
exit "${RC}"
