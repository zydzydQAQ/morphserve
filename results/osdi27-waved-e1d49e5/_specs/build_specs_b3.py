#!/usr/bin/env python3
"""Generate Wave D Batch 3 (2x8 = 16-GPU Multi-Node Ethernet q=1.60) container wrapper & Kairos job spec."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5/_specs")
DRIVER_PY = (SPEC_DIR / "driver_waved_b3.py").read_text(encoding="utf-8")
DRIVER_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_PY.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
RUN_ID = "waved_b3_16g_e1d49e5"
JOB_NAME = "ms-waved-b3-16g-e1d49e5"
OUT_ROOT = "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5"
OUT_DIR = f"{OUT_ROOT}/b3_multinode_16g_q160"

VERIFY_ENV_PY = """import json, os, socket, subprocess, sys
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
tmp_rf.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
os.replace(tmp_rf, runtime_facts_path)
print(
    f"RUNTIME_FACTS_AUGMENTED node_rank={os.environ.get('RANK', '0')} "
    f"host={rf['hostname']} gpus={len(smi_live)}",
    flush=True,
)
"""


def make_run_sh() -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Preserve platform-injected $RANK, $MASTER_ADDR, $MASTER_PORT verbatim!
export WORLD_SIZE="${{WORLD_SIZE:-2}}"
export NCCL_IB_DISABLE="${{NCCL_IB_DISABLE:-1}}"

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waved-e1d49e5"
export KAIROS_RUN_ID="{RUN_ID}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="815"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"
export KAIROS_DISABLE_TEE="1"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

NODE_RANK="${{RANK:-0}}"
exec > >(tee -a "${{RUN_DIR}}/run_waved_b3-node${{NODE_RANK}}.log") 2>&1

# Pin ALL ephemeral caches strictly under /tmp/morphserve-{RUN_ID} (NEVER under /shared)
export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-{RUN_ID}"
export HF_HOME="${{MORPHSERVE_LOCAL_TMP}}/hf_home"
export TRITON_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/torchinductor_cache"
export XDG_CACHE_HOME="${{MORPHSERVE_LOCAL_TMP}}/xdg_cache"
export TMPDIR="${{MORPHSERVE_LOCAL_TMP}}/tmp"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "/tmp/waved"

if [ "${{NODE_RANK}}" = "0" ]; then
  kairos_check_shared_storage
fi

BAGEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
if [ ! -f "${{BAGEL_DIR}}/MODEL_MANIFEST.json" ] || [ ! -f "${{BENCH_DIR}}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest on node_rank=${{NODE_RANK}}" >&2
  exit 1
fi

echo "==== [WAVED-B3] ENV CHECK node_rank=${{NODE_RANK}} $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) RANK=${{RANK:-unset}} WORLD_SIZE=${{WORLD_SIZE:-unset}} MASTER_ADDR=${{MASTER_ADDR:-unset}} MASTER_PORT=${{MASTER_PORT:-unset}} NCCL_IB_DISABLE=${{NCCL_IB_DISABLE:-unset}}"
echo "BUILD=${{BUILD}} KAIROS_BUILD=${{KAIROS_BUILD}} RUN_DIR=${{RUN_DIR}} OUT_DIR={OUT_DIR}"
echo "HF_HOME=${{HF_HOME}} TRITON_CACHE_DIR=${{TRITON_CACHE_DIR}} TORCHINDUCTOR_CACHE_DIR=${{TORCHINDUCTOR_CACHE_DIR}} XDG_CACHE_HOME=${{XDG_CACHE_HOME}} TMPDIR=${{TMPDIR}}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env_b3.py
{VERIFY_ENV_PY}PYEOF

python3 -m py_compile /tmp/waved/verify_env_b3.py

mkdir -p "{OUT_DIR}"
RF_PATH="{OUT_DIR}/runtime-facts-node${{NODE_RANK}}.json"
python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RF_PATH}}" \\
  --model-dir "bagel=${{BAGEL_DIR}}"

python3 /tmp/waved/verify_env_b3.py \\
  "${{BUILD}}/BUILD_INFO.json" \\
  "${{RF_PATH}}" \\
  "{BUILD}"

if [ "${{NODE_RANK}}" = "0" ]; then
  cp "${{BUILD}}/BUILD_INFO.json" "{OUT_DIR}/.BUILD_INFO.json.tmp.$$"
  mv -f "{OUT_DIR}/.BUILD_INFO.json.tmp.$$" "{OUT_DIR}/BUILD_INFO.json"
fi

printf '%s' '{DRIVER_GZ_B64}' | base64 -d | gzip -dc > /tmp/waved/driver_waved_b3.py
python3 -m py_compile /tmp/waved/driver_waved_b3.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_m25_* /tmp/ms_waved_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved_b3.py \\
  --model-dir "${{BAGEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-dir "{OUT_DIR}" \\
  --gpus-per-node 8 \\
  --qps 1.60
RC=$?
set -e

if [ "${{NODE_RANK}}" = "0" ]; then
  echo "==== [WAVED-B3] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${{RC}} ===="
  du -sh "{OUT_DIR}" "${{RUN_DIR}}" || true
  df -h /shared || true
  kairos_check_shared_storage
fi
echo "==== [WAVED-B3] ALL DONE node_rank=${{NODE_RANK}} rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_job_spec(sh_text: str) -> dict:
    sh_gz_b64 = base64.b64encode(gzip.compress(sh_text.encode("utf-8"), compresslevel=9)).decode("ascii")
    cmd = (
        f"mkdir -p /tmp/waved && "
        f"printf '%s' '{sh_gz_b64}' | base64 -d | gzip -dc > /tmp/waved/run_waved_b3.sh && "
        f"chmod +x /tmp/waved/run_waved_b3.sh && "
        f"exec bash /tmp/waved/run_waved_b3.sh"
    )
    return {
        "name": JOB_NAME,
        "image": IMAGE,
        "workers": 2,
        "gpus_per_worker": 8,
        "mount_shared": True,
        "command": cmd,
        "env": [
            {"name": "KAIROS_PROJECT", "value": "MORPHSERVE"},
            {"name": "KAIROS_RUN_SUBDIR", "value": "osdi27-waved-e1d49e5"},
            {"name": "KAIROS_RUN_ID", "value": RUN_ID},
            {"name": "KAIROS_BUILD", "value": BUILD},
            {"name": "KAIROS_REQUIRE_BUILD", "value": "1"},
            {"name": "KAIROS_MAX_USED_GIB", "value": "815"},
            {"name": "KAIROS_MAX_PERCENT", "value": "85"},
            {"name": "KAIROS_EXECUTION_IMAGE", "value": IMAGE},
            {"name": "MORPHSERVE_BENCH_DIR", "value": "/shared/data/MORPHSERVE/benchmarks/interleaved-bench-v2"},
        ],
    }


def main() -> None:
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waved_b3.py")], check=True)
    sh_b3 = make_run_sh()
    sh_path = SPEC_DIR / "run_waved_b3.sh"
    sh_path.write_text(sh_b3, encoding="utf-8")
    subprocess.run(["bash", "-n", str(sh_path)], check=True)

    spec_b3 = make_job_spec(sh_b3)
    b64_part = spec_b3["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_sh = gzip.decompress(base64.b64decode(b64_part)).decode("utf-8")
    assert dec_sh == sh_b3, "shell roundtrip mismatch"
    py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
    assert dec_py == DRIVER_PY, "driver roundtrip mismatch"

    spec_path = SPEC_DIR / "job_waved_b3.json"
    spec_path.write_text(json.dumps(spec_b3, indent=2) + "\n", encoding="utf-8")
    print(
        f"GENERATED & VERIFIED OK: job={JOB_NAME} workers={spec_b3['workers']} "
        f"gpus_per_worker={spec_b3['gpus_per_worker']} driver_py={len(DRIVER_PY)}B "
        f"run_sh={len(sh_b3)}B cmd={len(spec_b3['command'])}B"
    )


if __name__ == "__main__":
    main()
