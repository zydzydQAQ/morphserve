#!/usr/bin/env python3
"""Generate Wave H container wrapper and Kairos API job spec (ms-waveh-h1-2mib-bi-e1d49e5-8g)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waveh-e1d49e5/_specs")
DRIVER = (SPEC_DIR / "driver_waveh_8g.py").read_text(encoding="utf-8")
DRIVER_GZ_B64 = base64.b64encode(gzip.compress(DRIVER.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
OUT_ROOT = "/shared/output/MORPHSERVE/osdi27-waveh-e1d49e5"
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
tmp_rf.write_text(json.dumps(rf, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
os.replace(tmp_rf, runtime_facts_path)
print(f"RUNTIME_FACTS_AUGMENTED node_rank={os.environ.get('RANK','0')} host={rf['hostname']} gpus={len(smi_live)}", flush=True)
"""

RUN_ID = "waveh_h1_2mib_bi_e1d49e5"
RUN_SH = f"""#!/usr/bin/env bash
set -euo pipefail

python3 - "/shared" "{MAX_USED_GIB}" "{MAX_PERCENT}" <<'PY'
import subprocess, sys
root, max_used, max_pct = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = subprocess.check_output(["df", "-BG", root], text=True).splitlines()[-1].split()
used, pct = int(out[2].rstrip("G")), int(out[4].rstrip("%"))
if used > max_used or pct >= max_pct:
    raise SystemExit(f"PRE-GATE stop line breached: used={{used}}G pct={{pct}}%")
print(f"PRE-GATE storage ok: used={{used}}G pct={{pct}}%", flush=True)
PY

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waveh-e1d49e5"
export KAIROS_RUN_ID="{RUN_ID}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="{MAX_USED_GIB}"
export KAIROS_MAX_PERCENT="{MAX_PERCENT}"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waveh_h1"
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
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/waveh"

kairos_check_shared_storage

MODEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
echo "==== [WAVEH-H1] HOST=$(hostname) BUILD=${{BUILD}} RUN_DIR=${{RUN_DIR}} ===="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waveh/verify_env_h1.py
{VERIFY_ENV_PY}PYEOF

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RUN_DIR}}/runtime-facts.json" --model-dir "bagel=${{MODEL_DIR}}"
python3 /tmp/waveh/verify_env_h1.py \\
  "${{BUILD}}/BUILD_INFO.json" "${{RUN_DIR}}/runtime-facts.json" "{BUILD}" "{EXPECTED_COMMIT}"

printf '%s' '{DRIVER_GZ_B64}' | base64 -d | gzip -dc > /tmp/waveh/driver_waveh_8g.py
python3 -m py_compile /tmp/waveh/driver_waveh_8g.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waveh_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waveh/driver_waveh_8g.py \\
  --model-dir "${{MODEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-root "{OUT_ROOT}" \\
  --run-dir "${{RUN_DIR}}" \\
  --run-id "${{KAIROS_RUN_ID}}" \\
  --num-gpus 8 \\
  --min-steady-sessions 80 \\
  --max-used-gib {MAX_USED_GIB} \\
  --max-pct {MAX_PERCENT} 2>&1 | tee "${{RUN_DIR}}/run_waveh_h1.log"
RC=${{PIPESTATUS[0]}}
set -e

du -sh "{OUT_ROOT}" "${{RUN_DIR}}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEH-H1] DONE rc=${{RC}} ===="
exit "${{RC}}"
"""

sh_path = SPEC_DIR / "run_waveh_h1.sh"
sh_path.write_text(RUN_SH, encoding="utf-8")
subprocess.run(["bash", "-n", str(sh_path)], check=True)
subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waveh_8g.py")], check=True)

sh_b64 = base64.b64encode(gzip.compress(RUN_SH.encode("utf-8"), compresslevel=9)).decode("ascii")
job_spec = {
    "name": "ms-waveh-h1-2mib-bi-e1d49e5-8g",
    "image": IMAGE,
    "workers": 1,
    "gpus_per_worker": 8,
    "mount_shared": True,
    "command": (
        f"mkdir -p /tmp/waveh && printf '%s' '{sh_b64}' | base64 -d | gzip -dc "
        "> /tmp/waveh/run_waveh_h1.sh && chmod +x /tmp/waveh/run_waveh_h1.sh && exec bash /tmp/waveh/run_waveh_h1.sh"
    ),
    "env": [
        {"name": "KAIROS_PROJECT", "value": "MORPHSERVE"},
        {"name": "KAIROS_RUN_SUBDIR", "value": "osdi27-waveh-e1d49e5"},
        {"name": "KAIROS_RUN_ID", "value": RUN_ID},
        {"name": "KAIROS_BUILD", "value": BUILD},
        {"name": "KAIROS_REQUIRE_BUILD", "value": "1"},
        {"name": "KAIROS_MAX_USED_GIB", "value": str(MAX_USED_GIB)},
        {"name": "KAIROS_MAX_PERCENT", "value": str(MAX_PERCENT)},
        {"name": "KAIROS_EXECUTION_IMAGE", "value": IMAGE},
        {"name": "MORPHSERVE_BENCH_DIR", "value": "/shared/data/MORPHSERVE/benchmarks/interleaved-bench-v2"},
    ],
}
spec_path = SPEC_DIR / "job_waveh_h1.json"
spec_path.write_text(json.dumps(job_spec, indent=2) + "\n", encoding="utf-8")
print(f"WROTE {spec_path} ({len(job_spec['command'])} bytes cmd, DNS len={len(job_spec['name'])})")
