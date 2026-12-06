#!/usr/bin/env python3
"""Generate Wave G container bash wrappers and Kairos API job specs (G1 8g 35GiB, G2 8g q1.10 -VMM, G3 16g Ethernet)."""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
import subprocess

SPEC_DIR = Path("/mnt/e/000_code/zyd-2026/morphserve/results/osdi27-waveg-e1d49e5/_specs")
DRIVER_8G = (SPEC_DIR / "driver_waveg_8g.py").read_text(encoding="utf-8")
DRIVER_16G = (SPEC_DIR / "driver_waveg_16g.py").read_text(encoding="utf-8")
DRIVER_8G_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_8G.encode("utf-8"), compresslevel=9)).decode("ascii")
DRIVER_16G_GZ_B64 = base64.b64encode(gzip.compress(DRIVER_16G.encode("utf-8"), compresslevel=9)).decode("ascii")

IMAGE = "192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2"
BUILD = "e1d49e5"
EXPECTED_COMMIT = "e1d49e567ae25c1a89493b58d50de3c75333349a"
OUT_ROOT = "/shared/output/MORPHSERVE/osdi27-waveg-e1d49e5"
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
    if not v or not v.startswith("/tmp/morphserve-waveg") or v.startswith("/shared"):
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


def make_run_8g_sh(job_key: str, run_id: str, part_dir: str) -> str:
    return f"""#!/usr/bin/env bash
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
export KAIROS_RUN_SUBDIR="osdi27-waveg-e1d49e5"
export KAIROS_RUN_ID="{run_id}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="{MAX_USED_GIB}"
export KAIROS_MAX_PERCENT="{MAX_PERCENT}"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waveg_{job_key}"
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
         "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "/tmp/waveg"

kairos_check_shared_storage

MODEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
echo "==== [WAVEG-{job_key.upper()}] HOST=$(hostname) BUILD=${{BUILD}} RUN_DIR=${{RUN_DIR}} ===="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waveg/verify_env_{job_key}.py
{VERIFY_ENV_PY}PYEOF

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RUN_DIR}}/runtime-facts.json" --model-dir "bagel=${{MODEL_DIR}}"
python3 /tmp/waveg/verify_env_{job_key}.py \\
  "${{BUILD}}/BUILD_INFO.json" "${{RUN_DIR}}/runtime-facts.json" "{BUILD}" "{EXPECTED_COMMIT}"

printf '%s' '{DRIVER_8G_GZ_B64}' | base64 -d | gzip -dc > /tmp/waveg/driver_waveg_8g.py
python3 -m py_compile /tmp/waveg/driver_waveg_8g.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_waveg_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waveg/driver_waveg_8g.py \\
  --job "{job_key}" \\
  --model-dir "${{MODEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-root "{OUT_ROOT}" \\
  --run-dir "${{RUN_DIR}}" \\
  --run-id "${{KAIROS_RUN_ID}}" \\
  --num-gpus 8 \\
  --min-steady-sessions 80 \\
  --max-used-gib {MAX_USED_GIB} \\
  --max-pct {MAX_PERCENT}
RC=$?
set -e

du -sh "{OUT_ROOT}/{part_dir}" "${{RUN_DIR}}" 2>/dev/null || true
df -h /shared || true
kairos_check_shared_storage
echo "==== [WAVEG-{job_key.upper()}] DONE rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_run_16g_sh(run_id: str, out_dir: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

export WORLD_SIZE="${{WORLD_SIZE:-2}}"
export NCCL_IB_DISABLE="${{NCCL_IB_DISABLE:-1}}"

export KAIROS_PROJECT="MORPHSERVE"
export KAIROS_RUN_SUBDIR="osdi27-waveg-e1d49e5"
export KAIROS_RUN_ID="{run_id}"
export KAIROS_BUILD="{BUILD}"
export KAIROS_REQUIRE_BUILD="1"
export KAIROS_MAX_USED_GIB="{MAX_USED_GIB}"
export KAIROS_MAX_PERCENT="{MAX_PERCENT}"
export KAIROS_EXECUTION_IMAGE="{IMAGE}"
export KAIROS_DISABLE_TEE="1"

python3 - "/shared" "{MAX_USED_GIB}" "{MAX_PERCENT}" <<'PY'
import subprocess, sys
root, max_used, max_pct = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = subprocess.check_output(["df", "-BG", root], text=True).splitlines()[-1].split()
used, pct = int(out[2].rstrip("G")), int(out[4].rstrip("%"))
if used > max_used or pct >= max_pct:
    raise SystemExit(f"PRE-GATE stop line breached: used={{used}}G pct={{pct}}%")
print(f"PRE-GATE storage ok: used={{used}}G pct={{pct}}%", flush=True)
PY

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

NODE_RANK="${{RANK:-0}}"
exec > >(tee -a "${{RUN_DIR}}/run_waveg_16g-node${{NODE_RANK}}.log") 2>&1

export MORPHSERVE_LOCAL_TMP="/tmp/morphserve-waveg_16g"
export HOME="${{MORPHSERVE_LOCAL_TMP}}/home"
export HF_HOME="${{MORPHSERVE_LOCAL_TMP}}/hf_home"
export TORCH_HOME="${{MORPHSERVE_LOCAL_TMP}}/torch_home"
export TRITON_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${{MORPHSERVE_LOCAL_TMP}}/torchinductor_cache"
export XDG_CACHE_HOME="${{MORPHSERVE_LOCAL_TMP}}/xdg_cache"
export TMPDIR="${{MORPHSERVE_LOCAL_TMP}}/tmp"
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "/tmp/waveg"

if [ "${{NODE_RANK}}" = "0" ]; then
  kairos_check_shared_storage
fi

BAGEL_DIR="${{MODELS}}/BAGEL-7B-MoT"
BENCH_DIR="${{MORPHSERVE_BENCH_DIR:-${{DATA}}/benchmarks/interleaved-bench-v2}}"
echo "==== [WAVEG-16G] node_rank=${{NODE_RANK}} HOST=$(hostname) MASTER=${{MASTER_ADDR:-unset}}:${{MASTER_PORT:-unset}} ===="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader

cat <<'PYEOF' > /tmp/waveg/verify_env_16g.py
{VERIFY_ENV_PY}PYEOF

mkdir -p "{out_dir}"
RF_PATH="{out_dir}/runtime-facts-node${{NODE_RANK}}.json"
python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \\
  --output "${{RF_PATH}}" --model-dir "bagel=${{BAGEL_DIR}}"
python3 /tmp/waveg/verify_env_16g.py \\
  "${{BUILD}}/BUILD_INFO.json" "${{RF_PATH}}" "{BUILD}" "{EXPECTED_COMMIT}"

if [ "${{NODE_RANK}}" = "0" ]; then
  cp "${{BUILD}}/BUILD_INFO.json" "{out_dir}/.BUILD_INFO.json.tmp.$$"
  mv -f "{out_dir}/.BUILD_INFO.json.tmp.$$" "{out_dir}/BUILD_INFO.json"
fi

printf '%s' '{DRIVER_16G_GZ_B64}' | base64 -d | gzip -dc > /tmp/waveg/driver_waveg_16g.py
python3 -m py_compile /tmp/waveg/driver_waveg_16g.py

_cleanup() {{
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_m25_* /tmp/ms_waveg_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}}
trap _cleanup EXIT

set +e
python3 -u /tmp/waveg/driver_waveg_16g.py \\
  --model-dir "${{BAGEL_DIR}}" \\
  --bench-root "${{BENCH_DIR}}" \\
  --out-dir "{out_dir}" \\
  --gpus-per-node 8 \\
  --qps 1.60
RC=$?
set -e

if [ "${{NODE_RANK}}" = "0" ]; then
  du -sh "{out_dir}" "${{RUN_DIR}}" 2>/dev/null || true
  df -h /shared || true
  kairos_check_shared_storage
fi
echo "==== [WAVEG-16G] DONE node_rank=${{NODE_RANK}} rc=${{RC}} ===="
exit "${{RC}}"
"""


def make_job_spec(name: str, workers: int, run_id: str, sh_text: str, sh_name: str) -> dict:
    assert len(name) <= 52, f"DNS-1123 name too long: {name}"
    sh_gz_b64 = base64.b64encode(gzip.compress(sh_text.encode("utf-8"), compresslevel=9)).decode("ascii")
    cmd = (
        f"mkdir -p /tmp/waveg && "
        f"printf '%s' '{sh_gz_b64}' | base64 -d | gzip -dc > /tmp/waveg/{sh_name} && "
        f"chmod +x /tmp/waveg/{sh_name} && "
        f"exec bash /tmp/waveg/{sh_name}"
    )
    return {
        "name": name,
        "image": IMAGE,
        "workers": workers,
        "gpus_per_worker": 8,
        "mount_shared": True,
        "command": cmd,
        "env": [
            {"name": "KAIROS_PROJECT", "value": "MORPHSERVE"},
            {"name": "KAIROS_RUN_SUBDIR", "value": "osdi27-waveg-e1d49e5"},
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
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waveg_8g.py")], check=True)
    subprocess.run(["python3", "-m", "py_compile", str(SPEC_DIR / "driver_waveg_16g.py")], check=True)

    jobs = [
        ("g1", 1, "ms-waveg-g1-35g-e1d49e5-8g", "waveg_g1_35g_e1d49e5",
         make_run_8g_sh("g1", "waveg_g1_35g_e1d49e5", "g1_bagel35g_q080_guard_controls"),
         "run_waveg_g1.sh", "job_waveg_g1_35g.json", DRIVER_8G),
        ("g2", 1, "ms-waveg-g2-vmm-e1d49e5-8g", "waveg_g2_vmm_e1d49e5",
         make_run_8g_sh("g2", "waveg_g2_vmm_e1d49e5", "g2_q110_vmm_ablation"),
         "run_waveg_g2.sh", "job_waveg_g2_vmm.json", DRIVER_8G),
        ("g3", 2, "ms-waveg-g3-16g-e1d49e5-16g", "waveg_g3_16g_e1d49e5",
         make_run_16g_sh("waveg_g3_16g_e1d49e5", f"{OUT_ROOT}/g3_multinode_16g_q160_guard_controls"),
         "run_waveg_g3.sh", "job_waveg_g3_16g.json", DRIVER_16G),
    ]

    for key, workers, name, run_id, sh_text, sh_name, json_name, exp_drv in jobs:
        sh_path = SPEC_DIR / sh_name
        sh_path.write_text(sh_text, encoding="utf-8")
        subprocess.run(["bash", "-n", str(sh_path)], check=True)
        spec = make_job_spec(name, workers, run_id, sh_text, sh_name)
        b64 = spec["command"].split("printf '%s' '", 1)[1].split("'", 1)[0]
        dec_sh = gzip.decompress(base64.b64decode(b64)).decode("utf-8")
        assert dec_sh == sh_text
        py_b64 = dec_sh.split("printf '%s' '", 1)[1].split("'", 1)[0]
        dec_py = gzip.decompress(base64.b64decode(py_b64)).decode("utf-8")
        assert dec_py == exp_drv
        (SPEC_DIR / json_name).write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"OK {key}: name={name} workers={workers} cmd={len(spec['command'])}B")


if __name__ == "__main__":
    main()
