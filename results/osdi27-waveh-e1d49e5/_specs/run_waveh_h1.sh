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
export KAIROS_RUN_SUBDIR="osdi27-waveh-e1d49e5"
export KAIROS_RUN_ID="waveh_h1_2mib_bi_e1d49e5"
export KAIROS_BUILD="e1d49e5"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="850"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waveh_h1"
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
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/waveh"

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
echo "==== [WAVEH-H1] HOST=$(hostname) BUILD=${BUILD} RUN_DIR=${RUN_DIR} ===="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waveh/verify_env_h1.py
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
    if not v or not v.startswith("/tmp/morphserve-waveh") or v.startswith("/shared"):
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
python3 /tmp/waveh/verify_env_h1.py \
  "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/runtime-facts.json" "e1d49e5" "e1d49e567ae25c1a89493b58d50de3c75333349a"

printf '%s' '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' | base64 -d | gzip -dc > /tmp/waveh/driver_waveh_8g.py
python3 -m py_compile /tmp/waveh/driver_waveh_8g.py

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waveh_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

set +e
python3 -u /tmp/waveh/driver_waveh_8g.py \
  --model-dir "${MODEL_DIR}" \
  --bench-root "${BENCH_DIR}" \
  --out-root "/shared/output/MORPHSERVE/osdi27-waveh-e1d49e5" \
  --run-dir "${RUN_DIR}" \
  --run-id "${KAIROS_RUN_ID}" \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --max-used-gib 850 \
  --max-pct 85 2>&1 | tee "${RUN_DIR}/run_waveh_h1.log"
RC=${PIPESTATUS[0]}
set -e

du -sh "/shared/output/MORPHSERVE/osdi27-waveh-e1d49e5" "${RUN_DIR}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEH-H1] DONE rc=${RC} ===="
exit "${RC}"
