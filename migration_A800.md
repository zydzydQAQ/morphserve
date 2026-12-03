# MorphServe A800-80GB NVLink Migration & Evaluation Runbook (`ssh 17501`)

> **Target Host**: `ssh 17501` (`di-20260324095734-ctgbb`, Volcengine ML Platform container instance)
> **Hardware**: `8× NVIDIA A800-SXM4-80GB` (`NV8` full-mesh NVLink), `109` online Xeon 8336C vCPUs (2 NUMA nodes), `1.8 TiB` RAM
> **Branches**: `A100` (unified backward-compatible codebase supporting A100-40GB PCIe + A800-80GB NVLink) → `A800` (experiment branch for adding A800 results cleanly with zero merge conflicts back into `A100`)
> **Durable Storage Namespace**: `/tos-vasp/jjj/morphserve/` (`FSX-tos-vasp`, `8.0E` free)
> **Fast Ephemeral Runtime Root**: `/dev/shm/jjj_morphserve/` (`tmpfs`, strictly isolated from other tenants in `/dev/shm`)

---

## 0. Verified Host Constraints & Guardrails (Read Before Running)

1. **No Docker on `17501` (Use Isolated `uv` Venv Instead)**:
   - `17501` is already a running container (`overlay` on `/`). Its Docker daemon has **no `nvidia` GPU runtime** (only `runc`), `/ebs/docker` has only `~17 GiB` free, and Docker Hub (`registry-1.docker.io`) is unreachable.
   - Instead, we build an isolated Python 3.12 `uv` virtualenv matching the exact Kairos software stack (`torch==2.13.0+cu129`, `vllm==0.30.0+cu129`, `vllm-omni==0.30.0`, `transformers 5.13–5.14`, `diffusers==0.40.0`) inside `/dev/shm/jjj_morphserve/venv`, and archive it as a `.tar.zst` under `/tos-vasp/jjj/morphserve/envs/` for instant restore after container restarts.
2. **CUDA Forward-Compatibility Requirement**:
   - `17501` host driver is `535.129.03` (native CUDA `12.2`), so `cu130`/`cu132` wheels fail (`driver too old`).
   - `17501` ships `/usr/local/cuda/compat/libcuda.so.575.51.03` (**CUDA `12.9` forward-compat**, verified `cuDriverGetVersion() == 12090`). Always export `LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64` (handled automatically by `env_a800.sh` below).
3. **Storage Safety Rules (Protect `/` and Other Tenants' `/dev/shm`)**:
   - `/`, `/root`, `/tmp`, and `/ebs/docker` share a `99 GiB` overlay with **only ~17 GiB free (84% used)**. **Never** write venvs, caches, models, build objects, or outputs to `/root` or `/tmp`.
   - `/dev/shm` (`1.3 TiB` total, ~`685 GiB` free) is shared with other tenants (`~659` existing entries). Keep **100%** of MorphServe scratch inside `/dev/shm/jjj_morphserve/` and **never** modify or delete anything outside `/dev/shm/jjj_morphserve/` (plus MorphServe's own `/dev/shm/ms_shm_*` IPC files).
   - Never run an unpacked Python virtualenv directly off `/tos-vasp`: `FSX-tos-vasp` object-store metadata latency makes `import torch` stall `>60 s`. Keep only archives, models, and compact results on `/tos-vasp/jjj/morphserve/`; run unpacked code/venv/caches from `/dev/shm/jjj_morphserve/`.
4. **Network & `tosutil` Facts**:
   - On `17501`: `hf-mirror.com` (`200`), `modelscope.cn` (`302`), `github.com` (`200`), `pypi.org` (`200`), and `wheels.vllm.ai` (`200`) are directly reachable; `huggingface.co` and `registry-1.docker.io` are blocked.
   - `tosutil` inside `17501` has an invalid bucket endpoint (`404`), so on `17501` read/write `/tos-vasp/jjj/morphserve/` directly through the POSIX mount. For local WSL → TOS transfers, run local `tosutil cp ... tos://tos-vasp/jjj/morphserve/...`.
5. **GPU Exclusivity Gate**:
   - `17501` is a multi-tenant node. Before any latency/SLO benchmark, verify all 8 GPUs are idle (`utilization.gpu < 5%` and low foreign memory usage). Always launch multi-hour runs inside `tmux`.

---

## 1. Directory Layout

| Path | Medium | Purpose |
| --- | --- | --- |
| `/tos-vasp/jjj/morphserve/envs/` | Durable TOS | Packed `morphserve_cu129_venv.tar.zst` (~4–5 GiB compressed) |
| `/tos-vasp/jjj/morphserve/data/` | Durable TOS | Pre-uploaded `morphserve_data_v1.tar.zst` (174 MB) + `SHA256SUMS.txt` |
| `/tos-vasp/jjj/morphserve/models/` | Durable TOS | Durable SHA256-verified `BAGEL-7B-MoT/` (~30 GiB) & `InternVL-U/` (~8.2 GiB) |
| `/tos-vasp/jjj/morphserve/results/` | Durable TOS | Persistent JSON reports synced after every stage |
| `/dev/shm/jjj_morphserve/repo/` | Fast tmpfs | `git` clone of branch `A800` + compiled `build/install/` |
| `/dev/shm/jjj_morphserve/venv/` | Fast tmpfs | Active Python 3.12 `cu129` environment (~8–10 GiB) |
| `/dev/shm/jjj_morphserve/data/` | Fast tmpfs | Unpacked `interleaved-bench-v1/`, `bench_sources/`, `internvlu_pkg/` |
| `/dev/shm/jjj_morphserve/models/` | Fast tmpfs | Fast local staging copy of model weights (~30 GiB BAGEL / ~8.2 GiB InternVL-U) |
| `/dev/shm/jjj_morphserve/tmp/` | Fast tmpfs | All redirected caches (`HOME`, `TMPDIR`, `HF_HOME`, `UV_CACHE_DIR`, `TRITON_CACHE_DIR`, etc.) |
| `/dev/shm/jjj_morphserve/results/` | Fast tmpfs | Live run output root (synced to TOS after each stage) |

---

## 2. Step-by-Step Setup on `17501`

### Step 2.1: Start `tmux`, Check Disk/GPU Headroom, and Create Isolated Workspace

```bash
ssh 17501
tmux new -s morphserve-a800

# Verify storage headroom (/ must stay well below 90%; /dev/shm needs >= 100 GiB free)
df -h / /dev/shm /tos-vasp
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv

# Create strictly isolated directories
mkdir -p /tos-vasp/jjj/morphserve/{envs,data,models,bundles,results}
mkdir -p /dev/shm/jjj_morphserve/{repo,data,models,tmp,results,calibration}
```

### Step 2.2: Write the Reusable Environment Wrapper (`env_a800.sh`)

Source this file in every shell / `tmux` pane so zero bytes leak onto `/` or `/root`:

```bash
cat <<'EOF' > /dev/shm/jjj_morphserve/env_a800.sh
# MorphServe A800-80GB NVLink runtime environment for host 17501.
export TOS_MS_ROOT="/tos-vasp/jjj/morphserve"
export SHM_MS_ROOT="/dev/shm/jjj_morphserve"
export MS_REPO="${SHM_MS_ROOT}/repo"
export MS_BUILD="${MS_REPO}/build/install"
export MS_VENV="${SHM_MS_ROOT}/venv"
export MS_DATA="${SHM_MS_ROOT}/data"
export MS_MODELS="${SHM_MS_ROOT}/models"
export MS_RESULTS="${SHM_MS_ROOT}/results"
export MS_CAL="${SHM_MS_ROOT}/calibration"

# CUDA 12.9 forward-compat driver (Driver 535.129.03 host + compat 575.51.03)
export LD_LIBRARY_PATH="/usr/local/cuda/compat:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${MS_VENV}/bin:/root/miniconda3/bin:/usr/local/cuda/bin:${PATH}"

# Redirect ALL caches and temp files away from / and /root (17 GiB limit)
export TMPDIR="${SHM_MS_ROOT}/tmp/tmp"
export HOME="${SHM_MS_ROOT}/tmp/home"
export XDG_CACHE_HOME="${SHM_MS_ROOT}/tmp/cache"
export UV_CACHE_DIR="${SHM_MS_ROOT}/tmp/cache/uv"
export PIP_CACHE_DIR="${SHM_MS_ROOT}/tmp/cache/pip"
export HF_HOME="${SHM_MS_ROOT}/tmp/cache/huggingface"
export TORCH_HOME="${SHM_MS_ROOT}/tmp/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="${SHM_MS_ROOT}/tmp/cache/torchinductor"
export TRITON_CACHE_DIR="${SHM_MS_ROOT}/tmp/cache/triton"
export MPLCONFIGDIR="${SHM_MS_ROOT}/tmp/cache/matplotlib"
export HF_ENDPOINT="https://hf-mirror.com"
mkdir -p "${TMPDIR}" "${HOME}" "${XDG_CACHE_HOME}" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" \
         "${HF_HOME}" "${TORCH_HOME}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${MPLCONFIGDIR}"

# MorphServe built library + Python package paths
export MORPHSERVE_BIN_DIR="${MS_BUILD}/bin"
export MORPHSERVE_LIB_DIR="${MS_BUILD}/lib"
export PYTHONPATH="${MS_BUILD}/python:${MS_REPO}/python${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# Activate calibrated A800 NVLink topology & solo SLO anchors once Stage 1 generates them
if [ -f "${MS_CAL}/hw_topology.json" ]; then
  export MORPHSERVE_TOPOLOGY_JSON="${MS_CAL}/hw_topology.json"
fi
if [ -f "${MS_CAL}/hw_op_profile.json" ]; then
  export MORPHSERVE_OP_PROFILE_JSON="${MS_CAL}/hw_op_profile.json"
fi

echo "== MorphServe A800 env ready: repo=${MS_REPO} venv=${MS_VENV} topo=${MORPHSERVE_TOPOLOGY_JSON:-default} op=${MORPHSERVE_OP_PROFILE_JSON:-default}"
EOF

source /dev/shm/jjj_morphserve/env_a800.sh
```

### Step 2.3: Pull Branch `A800` and Build Native C++17 Core

**Primary (GitHub HTTPS clone/pull)**:

```bash
# If the repository is private, export your GitHub PAT or use credential helper (never commit tokens):
#   git clone -b A800 "https://<USER>:<PAT>@github.com/zydzydQAQ/morphserve.git" "${MS_REPO}"
# For public / interactively authenticated clone:
if [ ! -d "${MS_REPO}/.git" ]; then
  git clone -b A800 https://github.com/zydzydQAQ/morphserve.git "${MS_REPO}"
else
  git -C "${MS_REPO}" fetch origin A800 && git -C "${MS_REPO}" checkout A800 && git -C "${MS_REPO}" pull --ff-only origin A800
fi
git -C "${MS_REPO}" log -n 3 --oneline
```

**Offline Fallback (Local WSL `git bundle` → `tosutil` → `17501`)**:

```bash
# [Run on LOCAL WSL only if GitHub auth is inconvenient on 17501]
# git -C /mnt/e/000_code/zyd-2026/morphserve bundle create /mnt/d/Transfer/MORPHSERVE/morphserve_A800.bundle A800
# /home/maxjay/tosutil cp /mnt/d/Transfer/MORPHSERVE/morphserve_A800.bundle tos://tos-vasp/jjj/morphserve/bundles/
#
# [Then on 17501]
# git clone -b A800 "${TOS_MS_ROOT}/bundles/morphserve_A800.bundle" "${MS_REPO}"
```

**Compile `libmorphserve_core.so`, `morphserve-sim`, and `tripool_vmm_probe` (Pure C++17, Zero `nvcc`)**:

```bash
MAX_JOBS=16 bash "${MS_REPO}/deploy/kairos/scripts/build_stage.sh"
cat "${MS_BUILD}/VMM_BUILD_STATUS.json"
```

### Step 2.4: Build (or Restore) the Isolated `cu129` Python Environment

If a packed archive already exists on `/tos-vasp/jjj/morphserve/envs/`, restore it in ~10 seconds:

```bash
ENV_ARCHIVE="${TOS_MS_ROOT}/envs/morphserve_cu129_venv.tar.zst"
if [ -f "${ENV_ARCHIVE}" ]; then
  echo "== Restoring packed cu129 venv from ${ENV_ARCHIVE} -> ${MS_VENV}"
  rm -rf "${MS_VENV}"
  tar --use-compress-program="zstd -d -T8" -xf "${ENV_ARCHIVE}" -C "${SHM_MS_ROOT}"
  source /dev/shm/jjj_morphserve/env_a800.sh
fi
```

Otherwise, build once inside `/dev/shm/jjj_morphserve/venv` (zero bytes on `/` or `/root`) and archive it to `/tos-vasp`:

```bash
if [ ! -x "${MS_VENV}/bin/python" ]; then
  uv venv --python /root/miniconda3/bin/python3 "${MS_VENV}"
  source /dev/shm/jjj_morphserve/env_a800.sh

  # 1) PyTorch 2.13.0 + cu129 (matches Kairos PyTorch 2.13.0 ABI while working on Driver 535 + cuda-compat 12.9)
  uv pip install --python "${MS_VENV}/bin/python" \
    --index-url https://download.pytorch.org/whl/cu129 \
    torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0

  # 2) vLLM 0.30.0+cu129 wheel + vLLM-Omni 0.30.0 + exact MorphServe runtime deps
  uv pip install --python "${MS_VENV}/bin/python" \
    --extra-index-url https://wheels.vllm.ai/0.30.0/cu129 \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    vllm==0.30.0+cu129 \
    vllm-omni==0.30.0 \
    "transformers>=5.13.0,<5.15" \
    diffusers==0.40.0 \
    kernels==0.16.1 \
    accelerate==1.12.0 \
    safetensors>=0.8.0 \
    einops>=0.8.1 \
    scipy>=1.11.0 \
    scikit-image \
    pyyaml \
    nvidia-ml-py \
    pytest

  # 3) Clean uv download cache before archiving so /dev/shm stays lean
  rm -rf "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}"
  mkdir -p "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}"

  # 4) Verify CUDA compat, VMM driver API, vllm_omni import, and full offline pytest suite
  "${MS_VENV}/bin/python" - <<'PY'
import ctypes, torch, vllm, vllm_omni, transformers, diffusers
lib = ctypes.CDLL("libcuda.so.1")
ver = ctypes.c_int()
rc = lib.cuDriverGetVersion(ctypes.byref(ver))
print("cuDriverGetVersion:", rc, ver.value)
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "avail:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count())
print("vllm:", vllm.__version__, "vllm_omni:", getattr(vllm_omni, "__version__", "ok"), "transformers:", transformers.__version__, "diffusers:", diffusers.__version__)
assert rc == 0 and ver.value >= 12090, f"Unexpected compat driver version: {ver.value}"
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1
PY

  # 5) Persist packed venv archive to /tos-vasp/jjj/morphserve/envs/
  tar --use-compress-program="zstd -T8 -3" -cf "${ENV_ARCHIVE}.tmp" -C "${SHM_MS_ROOT}" venv
  mv -f "${ENV_ARCHIVE}.tmp" "${ENV_ARCHIVE}"
  ls -lh "${ENV_ARCHIVE}"
fi

# Verify root disk stayed untouched and run MorphServe offline unit tests on 17501 (1.8 TiB RAM)
df -h / /dev/shm
"${MS_VENV}/bin/python" -m pytest "${MS_REPO}/tests/python" -m "not slow" -q
```

### Step 2.5: Unpack Pre-Uploaded Benchmark Data (`174 MB`)

Benchmark data (`interleaved-bench-v1/`, `bench_sources/`, `internvlu_pkg/`) is pre-uploaded to `/tos-vasp/jjj/morphserve/data/morphserve_data_v1.tar.zst`. Verify and unpack into `/dev/shm/jjj_morphserve/data/`:

```bash
(cd "${TOS_MS_ROOT}/data" && sha256sum -c SHA256SUMS.txt)
tar --use-compress-program="zstd -d -T8" -xf "${TOS_MS_ROOT}/data/morphserve_data_v1.tar.zst" -C "${MS_DATA}"
ls -la "${MS_DATA}/interleaved-bench-v1/BENCH_MANIFEST.json" "${MS_DATA}/internvlu_pkg/internvlu"
```

### Step 2.6: Acquire & SHA256-Verify Model Weights

#### Primary Path (Recommended): Direct Download on `17501` via `hf-mirror.com`

Download into fast `/dev/shm/jjj_morphserve/models/` first (16-worker parallel Range download + SHA256 check), then persist once to `/tos-vasp/jjj/morphserve/models/`.

```bash
# 1) BAGEL-7B-MoT (~28-30 GiB, locked to exact Kairos commit SHA)
BAGEL_REV="5019f57d168e5816e8f3f701b17cc816bb7cf24b"
if [ -f "${TOS_MS_ROOT}/models/BAGEL-7B-MoT/MODEL_MANIFEST.json" ]; then
  echo "== Staging existing BAGEL-7B-MoT from TOS -> ${MS_MODELS}/BAGEL-7B-MoT"
  rsync -a --info=progress2 "${TOS_MS_ROOT}/models/BAGEL-7B-MoT/" "${MS_MODELS}/BAGEL-7B-MoT/"
else
  "${MS_VENV}/bin/python" -m morphserve.tools.fetch_hf \
    --repo-id "ByteDance-Seed/BAGEL-7B-MoT" \
    --revision "${BAGEL_REV}" \
    --dest "${MS_MODELS}/BAGEL-7B-MoT" \
    --endpoint "https://hf-mirror.com" \
    --max-workers 16 \
    --chunk-mib 16
  "${MS_VENV}/bin/python" -m morphserve.tools.verify_model \
    --dest "${MS_MODELS}/BAGEL-7B-MoT" \
    --revision "${BAGEL_REV}"
  # Persist durable copy to /tos-vasp
  mkdir -p "${TOS_MS_ROOT}/models/BAGEL-7B-MoT"
  rsync -a --info=progress2 "${MS_MODELS}/BAGEL-7B-MoT/" "${TOS_MS_ROOT}/models/BAGEL-7B-MoT/"
fi

# 2) InternVL-U (~8.16 GiB, required for Stage 3 cross-architecture evaluation)
IVLU_REV="f012d760e69712bb47f7d3d09a24280f346cee01"
if [ -f "${TOS_MS_ROOT}/models/InternVL-U/MODEL_MANIFEST.json" ]; then
  echo "== Staging existing InternVL-U from TOS -> ${MS_MODELS}/InternVL-U"
  rsync -a --info=progress2 "${TOS_MS_ROOT}/models/InternVL-U/" "${MS_MODELS}/InternVL-U/"
else
  "${MS_VENV}/bin/python" -m morphserve.tools.fetch_hf \
    --repo-id "InternVL-U/InternVL-U" \
    --revision "${IVLU_REV}" \
    --dest "${MS_MODELS}/InternVL-U" \
    --endpoint "https://hf-mirror.com" \
    --max-workers 16 \
    --chunk-mib 16
  "${MS_VENV}/bin/python" -m morphserve.tools.verify_model \
    --dest "${MS_MODELS}/InternVL-U" \
    --revision "${IVLU_REV}"
  mkdir -p "${TOS_MS_ROOT}/models/InternVL-U"
  rsync -a --info=progress2 "${MS_MODELS}/InternVL-U/" "${TOS_MS_ROOT}/models/InternVL-U/"
fi
```

*(Note: If `hf-mirror.com` throttles, you can also pull via `modelscope` on `17501` using `uv pip install modelscope` and `modelscope download`, then verify file sizes against `MODEL_MANIFEST.json`, or use the local WSL fallback below.)*

#### Fallback Path: Local WSL Download → `tosutil cp` → Verify on `17501`

> **Local WSL Disk Guardrail**: Local `D:` has ~`52 GiB` free (`E:` has ~`23 GiB` free). Stage **one model at a time** under `/mnt/d/Transfer/MORPHSERVE/`, upload with `/home/maxjay/tosutil cp -r`, SHA256-verify on `17501`, and **only then** delete the local staging copy before downloading the next model.

```bash
# [Run on LOCAL WSL — check D: space first, require >= 35 GiB free for BAGEL]
df -h /mnt/d
mkdir -p /mnt/d/Transfer/MORPHSERVE/BAGEL-7B-MoT
PYTHONPATH=/mnt/e/000_code/zyd-2026/morphserve/python python3 -m morphserve.tools.fetch_hf \
  --repo-id "ByteDance-Seed/BAGEL-7B-MoT" \
  --revision "5019f57d168e5816e8f3f701b17cc816bb7cf24b" \
  --dest /mnt/d/Transfer/MORPHSERVE/BAGEL-7B-MoT \
  --endpoint "https://hf-mirror.com" \
  --max-workers 8

# Upload to isolated TOS subdir
/home/maxjay/tosutil cp -r -u /mnt/d/Transfer/MORPHSERVE/BAGEL-7B-MoT tos://tos-vasp/jjj/morphserve/models/

# Verify on 17501 BEFORE deleting local copy:
#   ssh 17501 'source /dev/shm/jjj_morphserve/env_a800.sh && python -m morphserve.tools.verify_model --dest /tos-vasp/jjj/morphserve/models/BAGEL-7B-MoT --revision 5019f57d168e5816e8f3f701b17cc816bb7cf24b'
# Only after verification prints status ok:
#   rm -rf /mnt/d/Transfer/MORPHSERVE/BAGEL-7B-MoT
# Then repeat the same steps for InternVL-U/InternVL-U (f012d760e69712bb47f7d3d09a24280f346cee01).
```

---

## 3. GPU Exclusivity Preflight Check (Run Before Every Stage!)

`17501` is shared with other containers. Run this check before starting any timing-sensitive stage; wait until all 8 GPUs are idle (`util <= 5%`, `mem_used <= 1000 MiB`) so co-tenant compute never contaminates A800 NVLink latency/SLO numbers:

```bash
"${MS_VENV}/bin/python" - <<'PY'
import subprocess, sys
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
busy = []
for line in out.strip().splitlines():
    idx, util, used, free = [int(x.strip()) for x in line.split(",")]
    print(f"GPU {idx}: util={util:3d}%  used={used:6d} MiB  free={free:6d} MiB")
    if util > 5 or used > 1500:
        busy.append((idx, util, used))
if busy:
    print(f"WARNING: Non-idle GPUs detected (other tenants active): {busy}", file=sys.stderr)
    sys.exit(1)
print("OK: All 8 A800-SXM4-80GB GPUs are idle and ready for clean benchmarking.")
PY
```

*(For 1-GPU Stage 1 microbenchmarks, you may optionally pin a single idle GPU with `CUDA_VISIBLE_DEVICES=<idle_gpu>` even while other GPUs are busy; for 8-GPU Stage 1 M2 and all Stage 2/3 runs, wait for all 8 GPUs to be idle.)*

---

## 4. A800-80GB NVLink Evaluation Pipeline

Every stage writes into `${MS_RESULTS}/<stage>/` and immediately mirrors compact JSON reports to `${TOS_MS_ROOT}/results/<stage>/`.

### Stage 0 / 1: NVLink Topology, CUDA VMM & M1–M4 Microbenchmarks + Hardware Calibration

```bash
source /dev/shm/jjj_morphserve/env_a800.sh
mkdir -p "${MS_RESULTS}/stage1"

# 1a) Hardware CUDA VMM probe (1 GPU — verifies cuMemCreate/cuMemAddressReserve under cuda-compat 12.9)
CUDA_VISIBLE_DEVICES=0 "${MORPHSERVE_BIN_DIR}/tripool_vmm_probe" | tee "${MS_RESULTS}/stage1/vmm-probe.log"

# 1b) Module 1: TriPool-VMM + BAGEL-7B-MoT 512^2 & 1024^2 solo timing / overlap / Scoped-VAE (1 GPU)
CUDA_VISIBLE_DEVICES=0 "${MS_VENV}/bin/python" -m morphserve.bench.validate_module1_bagel \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --output-dir "${MS_RESULTS}/stage1/module1" \
  --steps 20 2>&1 | tee "${MS_RESULTS}/stage1/module1.log"

# 1c) Module 3: FlashPrefix-CFG + GPU Loopback (1 GPU)
CUDA_VISIBLE_DEVICES=0 "${MS_VENV}/bin/python" -m morphserve.bench.validate_module3_cfg_loopback \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --output-dir "${MS_RESULTS}/stage1/module3" \
  --steps 20 2>&1 | tee "${MS_RESULTS}/stage1/module3.log"

# 1d) Module 4: Mid-DiT Preemption + Unloaded A800 Solo AR TPOT Anchor + Packed AR (1 GPU)
CUDA_VISIBLE_DEVICES=0 "${MS_VENV}/bin/python" -m morphserve.bench.validate_module4_preemption \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --output-dir "${MS_RESULTS}/stage1/module4" \
  --steps 20 2>&1 | tee "${MS_RESULTS}/stage1/module4.log"

# 1e) Module 2: Live 8xA800 NVLink P2P Bandwidth, Dual-Socket NUMA Mirror & Path-A/Path-B Crossover (8 GPUs)
"${MS_VENV}/bin/python" -m morphserve.bench.validate_module2_dualpath \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --output-dir "${MS_RESULTS}/stage1/module2" \
  --steps 20 2>&1 | tee "${MS_RESULTS}/stage1/module2.log"

# 1f) Generate calibrated A800-80GB NVLink topology + 2x AR / 3x DiT solo SLO anchor files
"${MS_VENV}/bin/python" -m morphserve.tools.calibrate_hw_profile \
  --module1-report "${MS_RESULTS}/stage1/module1/module1-report.json" \
  --module2-report "${MS_RESULTS}/stage1/module2/module2-report.json" \
  --module4-report "${MS_RESULTS}/stage1/module4/module4-report.json" \
  --out-dir "${MS_CAL}"

# Inspect generated NVLink caps and A800-calibrated SLOs vs A100 reference, then re-source env
cat "${MS_CAL}/hw_op_profile.json"
source /dev/shm/jjj_morphserve/env_a800.sh

# Persist Stage 1 + calibration artifacts to TOS
rsync -a "${MS_RESULTS}/stage1/" "${TOS_MS_ROOT}/results/stage1/"
rsync -a "${MS_CAL}/" "${TOS_MS_ROOT}/results/calibration/"
```

> **Checkpoint**: Confirm `echo "$MORPHSERVE_TOPOLOGY_JSON"` and `echo "$MORPHSERVE_OP_PROFILE_JSON"` are now populated before starting Stage 2. Every Stage 2 & 3 runner below automatically applies the real measured NVLink topology and A800 $2\times$ AR / $3\times$ DiT SLO anchors symmetrically across all policies (including standalone `vLLM-Omni`).

---

### Stage 2a: `8×A800` `BAGEL-7B-MoT` Suite A QPS Sweep (Unconstrained 80 GB + Standalone `vLLM-Omni 0.30.0`)

Sweeps the A100 6-point grid (`0.15..1.10` RPS) plus extended high-load A800 saturation points (`1.40, 1.80` RPS):

```bash
source /dev/shm/jjj_morphserve/env_a800.sh
mkdir -p "${MS_RESULTS}/stage2a_suite_a" "${MS_RESULTS}/stage2a_vllm_omni"

# 2a-1) Unified same-harness policies (morphserve, monolithic_dp, monolithic_kv_swap, static_nccl_fission, prism_tetriserve_coloc)
"${MS_VENV}/bin/python" -m morphserve.bench.run_phase2_bagel_main \
  --mode suite_a \
  --skip-ablations \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --bench-root "${MS_DATA}/interleaved-bench-v1" \
  --output-dir "${MS_RESULTS}/stage2a_suite_a" \
  --num-gpus 8 \
  --qps-points "0.15,0.20,0.25,0.40,0.80,1.10,1.40,1.80" \
  2>&1 | tee "${MS_RESULTS}/stage2a_suite_a/run.log"

rsync -a "${MS_RESULTS}/stage2a_suite_a/" "${TOS_MS_ROOT}/results/stage2a_suite_a/"

# 2a-2) Standalone zero-hook upstream vLLM-Omni 0.30.0 baseline across the exact same QPS grid
for qps in 0.15 0.20 0.25 0.40 0.80 1.10 1.40 1.80; do
  qtag="qps$(echo "${qps}" | tr '.' '_')"
  echo "== [Stage 2a vLLM-Omni 8xA800] offered_qps=${qps}"
  "${MS_VENV}/bin/python" -m morphserve.bench.run_vllm_omni_baseline_8gpu \
    --suite "${MS_DATA}/interleaved-bench-v1/suites/main_mix_v2_80.json" \
    --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
    --bench-root "${MS_DATA}/interleaved-bench-v1" \
    --num-gpus 8 \
    --offered-qps "${qps}" \
    --backend vllm_omni_pipeline \
    --output "${MS_RESULTS}/stage2a_vllm_omni/vanilla_vllm_omni_${qtag}.json" \
    2>&1 | tee "${MS_RESULTS}/stage2a_vllm_omni/run_${qtag}.log"
done

rsync -a "${MS_RESULTS}/stage2a_vllm_omni/" "${TOS_MS_ROOT}/results/stage2a_vllm_omni/"
```

---

### Stage 2b: `8×A800` `BAGEL-7B-MoT` Online Phase-Shift (`360 s`) + Fixed Disaggregated Splits (`2U:6G` / `4U:4G` / `6U:2G`)

Directly tests whether static disaggregation still suffers modality compute stranding under `AR80:20 → AR20:80 → AR50:50` even with full `NV8` NVLink P2P bandwidth (`--skip-accuracy` skips the redundant 165-session parity check already verified on A100; omit `--skip-accuracy` only if you also want to re-verify parity on A800):

```bash
source /dev/shm/jjj_morphserve/env_a800.sh
mkdir -p "${MS_RESULTS}/stage2b_phase_shift"

# Primary Phase-Shift at q=0.80 RPS (direct A100 match)
"${MS_VENV}/bin/python" -m morphserve.bench.run_phase2_bagel_main \
  --mode suite_b \
  --skip-accuracy \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --bench-root "${MS_DATA}/interleaved-bench-v1" \
  --output-dir "${MS_RESULTS}/stage2b_phase_shift/q0_80" \
  --num-gpus 8 \
  --phase-shift-qps 0.80 \
  2>&1 | tee "${MS_RESULTS}/stage2b_phase_shift/run_q0_80.log"

# High-load A800 NVLink Phase-Shift at q=1.20 RPS (stresses 80 GB SXM4 saturation)
"${MS_VENV}/bin/python" -m morphserve.bench.run_phase2_bagel_main \
  --mode suite_b \
  --skip-accuracy \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --bench-root "${MS_DATA}/interleaved-bench-v1" \
  --output-dir "${MS_RESULTS}/stage2b_phase_shift/q1_20" \
  --num-gpus 8 \
  --phase-shift-qps 1.20 \
  2>&1 | tee "${MS_RESULTS}/stage2b_phase_shift/run_q1_20.log"

rsync -a "${MS_RESULTS}/stage2b_phase_shift/" "${TOS_MS_ROOT}/results/stage2b_phase_shift/"
```

---

### Stage 2c: `8×A800` `BAGEL-7B-MoT` M1–M4 Leave-One-Out Ablations

Isolates how each module's contribution shifts from `A100-40GB PCIe` to `A800-80GB NVLink` (runs `full_morphserve` + single-variable LOO ablations + `twostage_shm` / `naive_host_offload` references):

```bash
source /dev/shm/jjj_morphserve/env_a800.sh
mkdir -p "${MS_RESULTS}/stage2c_ablations"

# Direct A100 comparison point (q=1.10 RPS)
"${MS_VENV}/bin/python" -m morphserve.bench.run_phase2_bagel_main \
  --mode suite_a \
  --ablations-only \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --bench-root "${MS_DATA}/interleaved-bench-v1" \
  --output-dir "${MS_RESULTS}/stage2c_ablations/q1_10" \
  --num-gpus 8 \
  --ablation-qps 1.10 \
  2>&1 | tee "${MS_RESULTS}/stage2c_ablations/run_q1_10.log"

# Optional high-load A800 knee point (q=1.40 RPS — adjust to the knee observed in Stage 2a)
"${MS_VENV}/bin/python" -m morphserve.bench.run_phase2_bagel_main \
  --mode suite_a \
  --ablations-only \
  --model-dir "${MS_MODELS}/BAGEL-7B-MoT" \
  --bench-root "${MS_DATA}/interleaved-bench-v1" \
  --output-dir "${MS_RESULTS}/stage2c_ablations/q1_40" \
  --num-gpus 8 \
  --ablation-qps 1.40 \
  2>&1 | tee "${MS_RESULTS}/stage2c_ablations/run_q1_40.log"

rsync -a "${MS_RESULTS}/stage2c_ablations/" "${TOS_MS_ROOT}/results/stage2c_ablations/"
```

---

### Stage 3: `8×A800` `InternVL-U` Cross-Architecture Validation (`80 GB` Burst & `12 GiB` Hard Quota)

```bash
source /dev/shm/jjj_morphserve/env_a800.sh
mkdir -p "${MS_RESULTS}/stage3_internvlu"

"${MS_VENV}/bin/python" -m morphserve.bench.validate_phase2_internvl_u \
  --model-dir "${MS_MODELS}/InternVL-U" \
  --vendor-dir "${MS_DATA}/internvlu_pkg" \
  --bench-root "${MS_DATA}/interleaved-bench-v1" \
  --output-dir "${MS_RESULTS}/stage3_internvlu" \
  --num-gpus 8 \
  --total-gpu-gib 80.0 \
  --qps 1.6 \
  --constrained-gib 12.0 \
  2>&1 | tee "${MS_RESULTS}/stage3_internvlu/run.log"

rsync -a "${MS_RESULTS}/stage3_internvlu/" "${TOS_MS_ROOT}/results/stage3_internvlu/"
```

---

## 5. Archiving Results Back to Git (`A800` Branch) & Safe Cleanup

### 5.1 Commit Compact JSON Results on Branch `A800`

Because `A800` was branched cleanly from `A100` with all code adaptations already in `A100`, committing only the A800 JSON artifacts into `results/osdi27-a800-80gb/` ensures a **conflict-free merge** back into `A100`:

```bash
source /dev/shm/jjj_morphserve/env_a800.sh
DST_RES="${MS_REPO}/results/osdi27-a800-80gb"
mkdir -p "${DST_RES}"

# Copy compact JSON reports only (exclude large .log files and raw image dirs)
rsync -a --include='*/' --include='*.json' --exclude='*' "${TOS_MS_ROOT}/results/" "${DST_RES}/"
find "${DST_RES}" -type f -name '*.json' | sort

git -C "${MS_REPO}" status -sb
git -C "${MS_REPO}" add results/osdi27-a800-80gb/
git -C "${MS_REPO}" commit -m "results(osdi27-a800): add 8xA800-80GB NVLink Stage 1/2/3 evaluation artifacts"
git -C "${MS_REPO}" push origin A800
```

### 5.2 Safe Cleanup After All Results Are Verified on TOS & Git

Only remove our own isolated `/dev/shm/jjj_morphserve` and MorphServe IPC shm entries — **never** run broad `rm` on `/dev/shm/*`:

```bash
# Verify durable TOS copies exist before freeing /dev/shm RAM
ls -la "${TOS_MS_ROOT}/results/" "${TOS_MS_ROOT}/envs/" "${TOS_MS_ROOT}/models/"

# Free ephemeral /dev/shm workspace (keeps durable TOS models/envs/data/results intact)
rm -rf /dev/shm/jjj_morphserve /dev/shm/ms_shm_*
df -h / /dev/shm
```

---

## 6. Troubleshooting Quick Reference

- **`CUDA initialization: driver too old (found version 12020)`**: You ran Python without sourcing `/dev/shm/jjj_morphserve/env_a800.sh` (missing `LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/cuda/lib64`) or accidentally installed a `cu130` wheel instead of `cu129`.
- **Root `/` disk usage rising above 85%**: Check `env | grep -E 'HOME|TMPDIR|CACHE|HF_HOME'` — every variable must point inside `/dev/shm/jjj_morphserve/tmp/`. Never write to `/root/.cache` or `/tmp`.
- **`NCCL` hang or slow P2P on NVLink**: Verify `nvidia-smi topo -m` shows `NV8` and unset any stale PCIe-forcing flags (`unset NCCL_P2P_DISABLE NCCL_SHM_DISABLE`). Keep `NCCL_P2P_LEVEL=NVL` (default auto-detected).
- **Container restarted and `/dev/shm/jjj_morphserve` disappeared**: Re-run Steps 2.1 → 2.2 → 2.3 (repo + C++ build takes ~5 s) → Step 2.4 restore branch (unpacking `morphserve_cu129_venv.tar.zst` takes ~10 s) → Step 2.5 (unpack data ~2 s) → Step 2.6 (`rsync` models from `${TOS_MS_ROOT}/models/`), then copy `${TOS_MS_ROOT}/results/calibration/` back to `${MS_CAL}` and resume at the next unfinished stage.
- **Comparing A800-calibrated vs. A100-constant SLOs**: Every JSON report stores both raw per-session/per-turn latencies and the active SLO thresholds; to additionally run with fixed A100 wall-clock SLO thresholds while keeping NVLink topology active, simply `unset MORPHSERVE_OP_PROFILE_JSON` while keeping `MORPHSERVE_TOPOLOGY_JSON` exported.
