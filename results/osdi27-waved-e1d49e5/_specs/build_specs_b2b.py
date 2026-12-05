#!/usr/bin/env python3
"""Generate Wave D Batch 2B container bash wrapper and Kairos API job spec (gzip+base64 compact)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5/_specs")
DRIVER_PY = (SPEC_DIR / "driver_waved_b2b.py").read_text(encoding="utf-8")
DRIVER_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_PY.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
RUN_ID = "waved_b2b_e1d49e5"
JOB_NAME = "ms-waved-b2b-e1d49e5-8g"
OUT_ROOT = "/shared/output/MORPHSERVE/osdi27-waved-e1d49e5"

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
    copy_dirs = ("b2b_bagel35g_q080", "b2b_internvlu_q160")
    copy_lines = "\n".join(
        f'mkdir -p "{OUT_ROOT}/{d}"\n'
        f'cp "${{RUN_DIR}}/BUILD_INFO.json" "{OUT_ROOT}/{d}/BUILD_INFO.json"\n'
        f'cp "${{RUN_DIR}}/runtime-facts.json" "{OUT_ROOT}/{d}/runtime-facts.json"'
        for d in copy_dirs
    )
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

export TMPDIR="${{MORPHSERVE_LOCAL_TMP}}/tmp"
mkdir -p "$TMPDIR" "/tmp/waved"

kairos_check_shared_storage

BAGEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
IVLU_DIR="${{MODELS}}/InternVL-U"
VENDOR_DIR="${{DATA}}/vendor/internvlu_pkg"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
if [ ! -f "${{BAGEL_DIR}}/MODEL_MANIFEST.json" ] || [ ! -f "${{IVLU_DIR}}/MODEL_MANIFEST.json" ] || [ ! -d "${{VENDOR_DIR}}/internvlu" ] || [ ! -f "${{BENCH_DIR}}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT, InternVL-U, internvlu_pkg, or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVED-B2B] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${{BUILD}} KAIROS_BUILD=${{KAIROS_BUILD}} RUN_DIR=${{RUN_DIR}}"
echo "HF_HOME=${{HF_HOME}} TRITON_CACHE_DIR=${{TRITON_CACHE_DIR}} TORCHINDUCTOR_CACHE_DIR=${{TORCHINDUCTOR_CACHE_DIR}} XDG_CACHE_HOME=${{XDG_CACHE_HOME}} TMPDIR=${{TMPDIR}}"
echo "BAGEL=${{BAGEL_DIR}} IVLU=${{IVLU_DIR}} VENDOR=${{VENDOR_DIR}} BENCH_DIR=${{BENCH_DIR}}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env_b2b.py
{VERIFY_ENV_PY}PYEOF

python3 -m py_compile /tmp/waved/verify_env_b2b.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RUN_DIR}}/runtime-facts.json" \\
  --model-dir "bagel=${{BAGEL_DIR}}" \\
  --model-dir "internvlu=${{IVLU_DIR}}"

python3 /tmp/waved/verify_env_b2b.py \\
  "${{BUILD}}/BUILD_INFO.json" \\
  "${{RUN_DIR}}/runtime-facts.json" \\
  "{BUILD}"

{copy_lines}

printf '%s' '{DRIVER_GZ_B64}' | base64 -d | gzip -dc > /tmp/waved/driver_waved_b2b.py
python3 -m py_compile /tmp/waved/driver_waved_b2b.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waved_* /tmp/ms_ivlu_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved_b2b.py \\
  --bagel-model-dir "${{BAGEL_DIR}}" \\
  --ivlu-model-dir "${{IVLU_DIR}}" \\
  --ivlu-vendor-dir "${{VENDOR_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-root "{OUT_ROOT}" \\
  --num-gpus 8 \\
  --min-steady-sessions 80 \\
  --bagel-qps 0.80 \\
  --bagel-quota-mib 35840 \\
  --ivlu-qps 1.60
RC=$?
set -e

echo "==== [WAVED-B2B] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${{RC}} ===="
du -sh "{OUT_ROOT}/b2b_bagel35g_q080" "{OUT_ROOT}/b2b_internvlu_q160" "${{RUN_DIR}}" || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVED-B2B] ALL DONE rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_job_spec(sh_text: str) -> dict:
    sh_gz_b64 = base64.b64encode(gzip.compress(sh_text.encode("utf-8"), compresslevel=9)).decode("ascii")
    cmd = (
        f"mkdir -p /tmp/waved && "
        f"printf '%s' '{sh_gz_b64}' | base64 -d | gzip -dc > /tmp/waved/run_waved_b2b.sh && "
        f"chmod +x /tmp/waved/run_waved_b2b.sh && "
        f"exec bash /tmp/waved/run_waved_b2b.sh"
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
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waved_b2b.py")], check=True)
    sh_b2b = make_run_sh()
    sh_path = SPEC_DIR / "run_waved_b2b.sh"
    sh_path.write_text(sh_b2b, encoding="utf-8")
    subprocess.run(["bash", "-n", str(sh_path)], check=True)

    spec_b2b = make_job_spec(sh_b2b)
    b64_part = spec_b2b["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_sh = gzip.decompress(base64.b64decode(b64_part)).decode("utf-8")
    assert dec_sh == sh_b2b, "shell roundtrip mismatch"
    py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
    dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
    assert dec_py == DRIVER_PY, "driver roundtrip mismatch"

    spec_path = SPEC_DIR / "job_waved_b2b.json"
    spec_path.write_text(json.dumps(spec_b2b, indent=2) + "\n", encoding="utf-8")
    print(
        f"GENERATED & VERIFIED OK: job={JOB_NAME} driver_py={len(DRIVER_PY)}B "
        f"run_sh={len(sh_b2b)}B cmd={len(spec_b2b['command'])}B"
    )


if __name__ == "__main__":
    main()
