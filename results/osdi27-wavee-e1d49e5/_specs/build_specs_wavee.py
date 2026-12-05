#!/usr/bin/env python3
"""Generate Wave E container bash wrappers and Kairos API job specs (gzip+base64 compact).

Generates both full-wave (`e1`, `e2`) and balanced post-stop-line resume (`e1r`, `e2r`) specs.
All scripts enforce a zero-write read-only `/shared` stop-line pre-gate BEFORE sourcing
`morphserve_common.sh` (limit <= 850 GiB and < 85%, matching `kairos_resources.py --max-used-gib 850 --max-percent 85`)
and keep ALL ephemeral caches + HOME strictly inside `/tmp/morphserve-wavee_*`.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-wavee-e1d49e5/_specs")
DRIVER_PY = (SPEC_DIR / "driver_wavee.py").read_text(encoding="utf-8")
DRIVER_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_PY.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
OUT_ROOT = "/shared/output/MORPHSERVE/osdi27-wavee-e1d49e5"
MAX_USED_GIB = 850
MAX_PERCENT = 85

VERIFY_ENV_PY = """import json, os, socket, subprocess, sys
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
tmp_rf.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
os.replace(tmp_rf, runtime_facts_path)
print(f"RUNTIME_FACTS_AUGMENTED host={rf['hostname']} gpus={len(smi_live)}", flush=True)
"""


def make_run_sh(job_key: str, run_id: str, du_dirs: list[str], extra_driver_args: str = "") -> str:
    du_targets = " ".join(f'"{OUT_ROOT}/{d}"' for d in du_dirs)
    return f"""#!/usr/bin/env bash
set -euo pipefail

# Zero-write read-only storage stop-line pre-gate BEFORE sourcing morphserve_common.sh (which creates RUN_DIR/tee log).
python3 - "/shared" "{MAX_USED_GIB}" "{MAX_PERCENT}" <<'PY'
import subprocess, sys
root, max_used, max_pct = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = subprocess.check_output(["df", "-BG", root], text=True).splitlines()[-1].split()
used = int(out[2].rstrip("G"))
pct = int(out[4].rstrip("%"))
if used > max_used or pct >= max_pct:
    raise SystemExit(
        f"PRE-GATE shared storage stop line reached on {{root}}: used={{used}}G pct={{pct}}% "
        f"(limit <= {{max_used}}G and < {{max_pct}}%) — aborting with 0 bytes written"
    )
print(f"PRE-GATE shared storage ok on {{root}}: used={{used}}G pct={{pct}}%", flush=True)
PY

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-wavee-e1d49e5"
export KAIROS_RUN_ID="{run_id}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="{MAX_USED_GIB}"
export KAIROS_MAX_PERCENT="{MAX_PERCENT}"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

# Pin ALL ephemeral caches AND HOME strictly inside /tmp/morphserve-wavee_{job_key} (NEVER under /shared)
export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-wavee_{job_key}"
export HOME="${{MORPHSERVE_LOCAL_TMP}}/home"
export HF_HOME="${{MORPHSERVE_LOCAL_TMP}}/hf_home"
export TORCH_HOME="${{MORPHSERVE_LOCAL_TMP}}/torch_home"
export TRITON_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/torchinductor_cache"
export XDG_CACHE_HOME="${{MORPHSERVE_LOCAL_TMP}}/xdg_cache"
export MPLCONFIGDIR="${{MORPHSERVE_LOCAL_TMP}}/matplotlib"
export CUDA_CACHE_PATH="${{MORPHSERVE_LOCAL_TMP}}/nv_compute_cache"
export TORCH_EXTENSIONS_DIR="${{MORPHSERVE_LOCAL_TMP}}/torch_extensions"
export TMPDIR="${{MORPHSERVE_LOCAL_TMP}}/tmp"
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \\
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/wavee"

kairos_check_shared_storage

MODEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
if [ ! -f "${{MODEL_DIR}}/MODEL_MANIFEST.json" ] || [ ! -f "${{BENCH_DIR}}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench v2 manifest" >&2
  exit 1
fi

echo "==== [WAVEE-{job_key.upper()}] ENV CHECK $(date -u +%Y-%m-%dT%H:%M:%SZ) ===="
echo "HOST=$(hostname) BUILD=${{BUILD}} KAIROS_BUILD=${{KAIROS_BUILD}} RUN_DIR=${{RUN_DIR}}"
echo "HOME=${{HOME}} HF_HOME=${{HF_HOME}} TORCH_HOME=${{TORCH_HOME}} TRITON_CACHE_DIR=${{TRITON_CACHE_DIR}} TORCHINDUCTOR_CACHE_DIR=${{TORCHINDUCTOR_CACHE_DIR}} XDG_CACHE_HOME=${{XDG_CACHE_HOME}} CUDA_CACHE_PATH=${{CUDA_CACHE_PATH}} TMPDIR=${{TMPDIR}}"
echo "MODEL=${{MODEL_DIR}} BENCH_DIR=${{BENCH_DIR}}"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/wavee/verify_env_{job_key}.py
{VERIFY_ENV_PY}PYEOF

python3 -m py_compile /tmp/wavee/verify_env_{job_key}.py

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RUN_DIR}}/runtime-facts.json" \\
  --model-dir "bagel=${{MODEL_DIR}}"

python3 /tmp/wavee/verify_env_{job_key}.py \\
  "${{BUILD}}/BUILD_INFO.json" \\
  "${{RUN_DIR}}/runtime-facts.json" \\
  "{BUILD}" \\
  "{EXPECTED_COMMIT}"

printf '%s' '{DRIVER_GZ_B64}' | base64 -d | gzip -dc > /tmp/wavee/driver_wavee.py
python3 -m py_compile /tmp/wavee/driver_wavee.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" "/tmp/morphserve-${{KAIROS_RUN_ID}}" /tmp/ms_wavee_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/wavee/driver_wavee.py \\
  --job "{job_key}" \\
  --model-dir "${{MODEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-root "{OUT_ROOT}" \\
  --run-dir "${{RUN_DIR}}" \\
  --run-id "${{KAIROS_RUN_ID}}" \\
  --num-gpus 8 \\
  --min-steady-sessions 80 \\
  --max-used-gib {MAX_USED_GIB} \\
  --max-pct {MAX_PERCENT}{extra_driver_args}
RC=$?
set -e

echo "==== [WAVEE-{job_key.upper()}] STORAGE SUMMARY $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=${{RC}} ===="
du -sh {du_targets} "${{RUN_DIR}}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEE-{job_key.upper()}] ALL DONE rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_job_spec(name: str, run_id: str, sh_text: str, sh_name: str) -> dict:
    assert len(name) <= 52, f"DNS-1123 name too long: {name}"
    sh_gz_b64 = base64.b64encode(gzip.compress(sh_text.encode("utf-8"), compresslevel=9)).decode("ascii")
    cmd = (
        f"mkdir -p /tmp/wavee && "
        f"printf '%s' '{sh_gz_b64}' | base64 -d | gzip -dc > /tmp/wavee/{sh_name} && "
        f"chmod +x /tmp/wavee/{sh_name} && "
        f"exec bash /tmp/wavee/{sh_name}"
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
            {"name": "KAIROS_RUN_SUBDIR", "value": "osdi27-wavee-e1d49e5"},
            {"name": "KAIROS_RUN_ID", "value": run_id},
            {"name": "KAIROS_BUILD", "value": BUILD},
            {"name": "KAIROS_REQUIRE_BUILD", "value": "1"},
            {"name": "KAIROS_MAX_USED_GIB", "value": str(MAX_USED_GIB)},
            {"name": "KAIROS_MAX_PERCENT", "value": str(MAX_PERCENT)},
            {"name": "KAIROS_EXECUTION_IMAGE", "value": IMAGE},
            {"name": "MORPHSERVE_BENCH_DIR", "value": "/shared/data/MORPHSERVE/benchmarks/interleaved-bench-v2"},
        ],
    }


def main() -> None:
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_wavee.py")], check=True)
    verify_tmp = SPEC_DIR / "verify_env.py"
    verify_tmp.write_text(VERIFY_ENV_PY, encoding="utf-8")
    subprocess.run(["python3", "-m", "py_compile", str(verify_tmp)], check=True)

    configs = [
        ("e1", "ms-wavee-e1-e1d49e5-8g", "wavee_e1_e1d49e5", ["e1_q080_40gb", "e1_guard_3x2", "e1_q015_025"], "run_wavee_e1.sh", "job_wavee_e1.json", ""),
        ("e2", "ms-wavee-e2-e1d49e5-8g", "wavee_e2_e1d49e5", ["e2_q040_guard_off_3seed", "e2_loo_q040"], "run_wavee_e2.sh", "job_wavee_e2.json", ""),
        ("e1_resume", "ms-wavee-e1r-e1d49e5-8g", "wavee_e1r_e1d49e5", ["e1_q080_40gb", "e1_q015_025"], "run_wavee_e1r.sh", "job_wavee_e1r.json", " \\\n  --resume"),
        ("e2_resume", "ms-wavee-e2r-e1d49e5-8g", "wavee_e2r_e1d49e5", ["e2_loo_q040", "e1_guard_3x2"], "run_wavee_e2r.sh", "job_wavee_e2r.json", " \\\n  --resume"),
    ]

    summary_parts: list[str] = []
    for job_key, job_name, run_id, du_dirs, sh_name, json_name, extra_args in configs:
        sh_text = make_run_sh(job_key, run_id, du_dirs, extra_args)
        sh_path = SPEC_DIR / sh_name
        sh_path.write_text(sh_text, encoding="utf-8")
        subprocess.run(["bash", "-n", str(sh_path)], check=True)

        spec = make_job_spec(job_name, run_id, sh_text, sh_name)
        b64_part = spec["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
        dec_sh = gzip.decompress(base64.b64decode(b64_part)).decode("utf-8")
        assert dec_sh == sh_text, f"shell roundtrip mismatch for {job_key}"
        py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
        dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
        assert dec_py == DRIVER_PY, f"driver roundtrip mismatch for {job_key}"

        (SPEC_DIR / json_name).write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        summary_parts.append(f"{job_key}={len(spec['command'])}B")

    print(f"GENERATED & VERIFIED OK: driver_py={len(DRIVER_PY)}B " + " ".join(summary_parts))


if __name__ == "__main__":
    main()
