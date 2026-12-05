#!/usr/bin/env python3
"""Generate Wave D Batch 1 container bash wrappers and Kairos API job specs (gzip+base64 compact)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waved-e1d49e5/_specs")
DRIVER_PY = (SPEC_DIR / "driver_waved.py").read_text(encoding="utf-8")
DRIVER_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_PY.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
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


def make_run_sh(job_key: str, run_id: str, copy_dirs: list[str]) -> str:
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
export KAIROS_RUN_ID="{run_id}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="805"
export KAIROS_MAX_PERCENT="80"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export TMPDIR="${{MORPHSERVE_LOCAL_TMP}}/tmp"
mkdir -p "$TMPDIR" "/tmp/waved"

kairos_check_shared_storage

MODEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
if [ ! -f "${{MODEL_DIR}}/MODEL_MANIFEST.json" ] || [ ! -f "${{BENCH_DIR}}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVED-{job_key.upper()}] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${{BUILD}} KAIROS_BUILD=${{KAIROS_BUILD}} RUN_DIR=${{RUN_DIR}}"
echo "HF_HOME=${{HF_HOME}} TRITON_CACHE_DIR=${{TRITON_CACHE_DIR}} TORCHINDUCTOR_CACHE_DIR=${{TORCHINDUCTOR_CACHE_DIR}} XDG_CACHE_HOME=${{XDG_CACHE_HOME}} TMPDIR=${{TMPDIR}}"
echo "MODEL=${{MODEL_DIR}} BENCH_DIR=${{BENCH_DIR}}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waved/verify_env.py
{VERIFY_ENV_PY}PYEOF

python3 -m py_compile /tmp/waved/verify_env.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RUN_DIR}}/runtime-facts.json" \\
  --model-dir "bagel=${{MODEL_DIR}}"

python3 /tmp/waved/verify_env.py \\
  "${{BUILD}}/BUILD_INFO.json" \\
  "${{RUN_DIR}}/runtime-facts.json" \\
  "{BUILD}"

{copy_lines}

printf '%s' '{DRIVER_GZ_B64}' | base64 -d | gzip -dc > /tmp/waved/driver_waved.py
python3 -m py_compile /tmp/waved/driver_waved.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waved_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waved/driver_waved.py \\
  --job "{job_key}" \\
  --model-dir "${{MODEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-root "{OUT_ROOT}" \\
  --num-gpus 8 \\
  --min-steady-sessions 80
RC=$?
set -e

echo "==== [WAVED-{job_key.upper()}] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${{RC}} ===="
du -sh "{OUT_ROOT}" || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVED-{job_key.upper()}] ALL DONE rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_job_spec(name: str, run_id: str, sh_text: str, sh_name: str) -> dict:
    sh_gz_b64 = base64.b64encode(gzip.compress(sh_text.encode("utf-8"), compresslevel=9)).decode("ascii")
    cmd = (
        f"mkdir -p /tmp/waved && "
        f"printf '%s' '{sh_gz_b64}' | base64 -d | gzip -dc > /tmp/waved/{sh_name} && "
        f"chmod +x /tmp/waved/{sh_name} && "
        f"exec bash /tmp/waved/{sh_name}"
    )
    return {
        "name": name,
        "image": IMAGE,
        "workers": 1,
        "gpus_per_worker": 8,
        "mount_shared": True,
        "command": cmd,
        "env": [
            {"name": "KAIROS_PROJECT", "value": "MORPHSERVE"},
            {"name": "KAIROS_RUN_SUBDIR", "value": "osdi27-waved-e1d49e5"},
            {"name": "KAIROS_RUN_ID", "value": run_id},
            {"name": "KAIROS_BUILD", "value": BUILD},
            {"name": "KAIROS_REQUIRE_BUILD", "value": "1"},
            {"name": "KAIROS_MAX_USED_GIB", "value": "805"},
            {"name": "KAIROS_MAX_PERCENT", "value": "80"},
            {"name": "KAIROS_EXECUTION_IMAGE", "value": IMAGE},
            {"name": "MORPHSERVE_BENCH_DIR", "value": "/shared/data/MORPHSERVE/benchmarks/interleaved-bench-v2"},
        ],
    }


def main() -> None:
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waved.py")], check=True)
    verify_tmp = SPEC_DIR / "verify_env.py"
    verify_tmp.write_text(VERIFY_ENV_PY, encoding="utf-8")
    subprocess.run(["python3", "-m", "py_compile", str(verify_tmp)], check=True)

    sh_b1a = make_run_sh("b1a", "waved_b1a_e1d49e5", ["b1a_q020_3seed", "b1a_guard_ablation"])
    sh_b1b = make_run_sh("b1b", "waved_b1b_e1d49e5", ["b1b_q040_3seed"])

    (SPEC_DIR / "run_waved_b1a.sh").write_text(sh_b1a, encoding="utf-8")
    (SPEC_DIR / "run_waved_b1b.sh").write_text(sh_b1b, encoding="utf-8")

    subprocess.run(["bash", "-n", str(SPEC_DIR / "run_waved_b1a.sh")], check=True)
    subprocess.run(["bash", "-n", str(SPEC_DIR / "run_waved_b1b.sh")], check=True)

    spec_b1a = make_job_spec("ms-waved-b1a-e1d49e5-8g", "waved_b1a_e1d49e5", sh_b1a, "run_waved_b1a.sh")
    spec_b1b = make_job_spec("ms-waved-b1b-e1d49e5-8g", "waved_b1b_e1d49e5", sh_b1b, "run_waved_b1b.sh")

    # Round-trip decode verification
    for label, spec, orig_sh in (("b1a", spec_b1a, sh_b1a), ("b1b", spec_b1b, sh_b1b)):
        b64_part = spec["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
        dec_sh = gzip.decompress(base64.b64decode(b64_part)).decode("utf-8")
        assert dec_sh == orig_sh, f"shell roundtrip mismatch for {label}"
        py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
        dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
        assert dec_py == DRIVER_PY, f"driver roundtrip mismatch for {label}"

    (SPEC_DIR / "job_waved_b1a.json").write_text(json.dumps(spec_b1a, indent=2) + "\n", encoding="utf-8")
    (SPEC_DIR / "job_waved_b1b.json").write_text(json.dumps(spec_b1b, indent=2) + "\n", encoding="utf-8")

    print(
        f"GENERATED & VERIFIED OK: driver_py={len(DRIVER_PY)}B "
        f"b1a_cmd={len(spec_b1a['command'])}B b1b_cmd={len(spec_b1b['command'])}B"
    )


if __name__ == "__main__":
    main()
