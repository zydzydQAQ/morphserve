#!/usr/bin/env python3
"""Generate Wave D Batch 2A container bash wrapper and Kairos API job spec (gzip+base64 compact)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5/_specs")
DRIVER_PY = (SPEC_DIR / "driver_waved_b2a.py").read_text(encoding="utf-8")
DRIVER_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_PY.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
RUN_ID = "waved_b2a_e1d49e5"
JOB_NAME = "ms-waved-b2a-e1d49e5-8g"
OUT_ROOT = "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5"
OUT_DIR = f"{OUT_ROOT}/b2a_fig7_skew_phaseshift"

VERIFY_ENV_PY = """import json, os, socket, subprocess, sys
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
runtime_facts_path.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
print(f"RUNTIME_FACTS_AUGMENTED host={rf['hostname']} gpus={len(smi_live)}", flush=True)
"""


def make_run_sh() -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waved-e1d49e5"
export KAIROS_RUN_ID="{RUN_ID}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="815"
export KAIROS_MAX_PERCENT="85"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-{RUN_ID}"
export HF_HOME="${{MORPHSERVE_LOCAL_TMP}}/hf_home"
export TRITON_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/torchinductor_cache"
export XDG_CACHE_HOME="${{MORPHSERVE_LOCAL_TMP}}/xdg_cache"
export TMPDIR="${{MORPHSERVE_LOCAL_TMP}}/tmp"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "/tmp/waved"

kairos_check_shared_storage

BAGEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
if [ ! -f "${{BAGEL_DIR}}/MODEL_MANIFEST.json" ] || [ ! -f "${{BENCH_DIR}}/BENCH_MANIFEST.json" ] || [ ! -f "${{BENCH_DIR}}/suites/phase_shift_360s.json" ]; then
  echo "error: missing BAGEL-7B-MoT, Interleaved-Bench v2 manifest, or suites/phase_shift_360s.json" >&2
  exit 1
fi

echo "==== [WAVED-B2A] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${{BUILD}} KAIROS_BUILD=${{KAIROS_BUILD}} RUN_DIR=${{RUN_DIR}}"
echo "HF_HOME=${{HF_HOME}} TRITON_CACHE_DIR=${{TRITON_CACHE_DIR}} TORCHINDUCTOR_CACHE_DIR=${{TORCHINDUCTOR_CACHE_DIR}} XDG_CACHE_HOME=${{XDG_CACHE_HOME}} TMPDIR=${{TMPDIR}}"
echo "BAGEL=${{BAGEL_DIR}} BENCH_DIR=${{BENCH_DIR}} OUT_DIR={OUT_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env_b2a.py
{VERIFY_ENV_PY}PYEOF

python3 -m py_compile /tmp/waved/verify_env_b2a.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RUN_DIR}}/runtime-facts.json" \\
  --model-dir "bagel=${{BAGEL_DIR}}"

python3 /tmp/waved/verify_env_b2a.py \\
  "${{BUILD}}/BUILD_INFO.json" \\
  "${{RUN_DIR}}/runtime-facts.json" \\
  "{BUILD}"

mkdir -p "{OUT_DIR}"
cp "${{RUN_DIR}}/BUILD_INFO.json" "{OUT_DIR}/BUILD_INFO.json"
cp "${{RUN_DIR}}/runtime-facts.json" "{OUT_DIR}/runtime-facts.json"

printf '%s' '{DRIVER_GZ_B64}' | base64 -d | gzip -dc > /tmp/waved/driver_waved_b2a.py
python3 -m py_compile /tmp/waved/driver_waved_b2a.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waved_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved_b2a.py \\
  --model-dir "${{BAGEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-dir "{OUT_DIR}" \\
  --num-gpus 8 \\
  --phase-shift-qps 0.80 \\
  --phase-duration-s 120.0
RC=$?
set -e

echo "==== [WAVED-B2A] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${{RC}} ===="
du -sh "{OUT_DIR}" "${{RUN_DIR}}" || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVED-B2A] ALL DONE rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_job_spec(sh_text: str) -> dict:
    sh_gz_b64 = base64.b64encode(gzip.compress(sh_text.encode("utf-8"), compresslevel=9)).decode("ascii")
    cmd = (
        f"mkdir -p /tmp/waved && "
        f"printf '%s' '{sh_gz_b64}' | base64 -d | gzip -dc > /tmp/waved/run_waved_b2a.sh && "
        f"chmod +x /tmp/waved/run_waved_b2a.sh && "
        f"exec bash /tmp/waved/run_waved_b2a.sh"
    )
    return {
        "name": JOB_NAME,
        "image": IMAGE,
        "workers": 1,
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
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waved_b2a.py")], check=True)
    sh_b2a = make_run_sh()
    sh_path = SPEC_DIR / "run_waved_b2a.sh"
    sh_path.write_text(sh_b2a, encoding="utf-8")
    subprocess.run(["bash", "-n", str(sh_path)], check=True)

    spec_b2a = make_job_spec(sh_b2a)
    b64_part = spec_b2a["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_sh = gzip.decompress(base64.b64decode(b64_part)).decode("utf-8")
    assert dec_sh == sh_b2a, "shell roundtrip mismatch"
    py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
    assert dec_py == DRIVER_PY, "driver roundtrip mismatch"

    spec_path = SPEC_DIR / "job_waved_b2a.json"
    spec_path.write_text(json.dumps(spec_b2a, indent=2) + "\n", encoding="utf-8")
    print(
        f"GENERATED & VERIFIED OK: job={JOB_NAME} driver_py={len(DRIVER_PY)}B "
        f"run_sh={len(sh_b2a)}B cmd={len(spec_b2a['command'])}B"
    )


if __name__ == "__main__":
    main()
