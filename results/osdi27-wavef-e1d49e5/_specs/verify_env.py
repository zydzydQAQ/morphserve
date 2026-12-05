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
    if not v or not v.startswith("/tmp/morphserve-wavef_") or v.startswith("/shared"):
        raise SystemExit(f"Unsafe cache/tmp path {k}={v!r}: must stay under /tmp/morphserve-wavef_*")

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
