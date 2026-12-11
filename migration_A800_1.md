# Crossfade 迁移至 8×A800-80GB SXM4 NVLink 实操与源码适配方案（`migration_A800_1.md`）

> **文档状态**：方案、实验矩阵与适配蓝图（已通过全部实验评审对齐，含精确 Run 预算与 Go/No-Go 熔断闸门；尚未修改源码或创建 `Dockerfile`）  
> **适用代码基线**：`Crossfade` RIFT 两平面架构（`HEAD = 955a3ec`，C++17 `_control`/`_vmm` pybind11 + `runtime/` + `bench/` + `bench/baselines/`）  
> **目标硬件平台**：单节点 `8×NVIDIA A800-SXM4-80GB`（Ampere `sm_80`，全互联 NVSwitch / NVLink 3.0，400 GB/s 双向 / ~200 GB/s 单向，80 GB HBM2e @ 2.0 TB/s）  
> **核心约束**：绝对不污染现有 A100 OSDI '27 canonical 结果目录 `results/`、`BASELINE_LOCK.sha256.json` 与 `Crossfade-Writing` SSOT 流水线；保持现有 A100 单测与控制面 API 100% 向下兼容。

---

## 0. A100-PCIe-40GB 与 A800-SXM4-80GB 物理差异总览

迁移前必须先厘清两代硬件的物理差异——这些差异直接决定了容器构建、SLO 标定、Motivation 补全、实验设计与源码适配的每一处细节：

| 物理维度 | 原 A100 节点（`A100-PCIE-40GB`） | 新 A800 节点（`A800-SXM4-80GB`） | 对 Crossfade 的直接影响 |
| --- | --- | --- | --- |
| **架构 / Compute Capability** | Ampere `sm_80` (8.0) | Ampere `sm_80` (8.0) | CUDA/Triton/FA2/kvcached 二进制完全兼容，零算子架构迁移成本 |
| **单卡 HBM 容量 & 带宽** | 40 GB（39.49 GiB 可用），1.55 TB/s | 80 GB（~79.2 GiB 可用），2.04 TB/s | `BAGEL`（27.5 GiB）剩余 ~51.7 GiB，常规 `b=1` 不会自然 OOM；需靠高 QPS / 高并发 / `b=2` VAE 与受限配额（35/40/12 GiB）双轨评估 |
| **TDP 与空载算子延迟** | 250 W PCIe（AR TPOT 50.7 ms，DiT 512²/1024² 243/940 ms/step） | 400 W SXM4（空载 AR/DiT 显著更快） | 必须用 Stage-1 A800 实测空载延迟重新标定 `OperatorSloProfile`（保持论文统一的 `2×` AR / `3×` DiT 归一化口径） |
| **GPU-to-GPU 互联** | PCIe Gen4 PHB（半节点 ~10.6 GB/s，跨 Socket UPI 4-pair 塌缩至 3.10 GB/s） | NVSwitch 全互联 NV12（任意两卡 ~175–190 GB/s 单向，节点聚合 ~800+ GB/s，无跨 Socket 塌缩） | (1) Dual-Path 路由交叉点大幅右移，State-Ship 代价骤降；(2) `ClusterTopology` 不能再把节点内强分为非对称 `IntraHalf`/`InterSocket`；(3) TetriServe Ulysses `SP=2/4/8` 在 NVLink 下可能获得正加速，必须实测重评 |
| **Host-to-Device (H2D) 链路** | PCIe Gen4（单卡 ~11.04 GB/s，每半节点聚合受限，需 `H2dLock=1`） | PCIe Gen4（单卡 ~24–25 GB/s，每 PCIe Root/NUMA 聚合带宽更高；NUMA 可能是 2 或 4 域） | `NumaMirror` 与 `H2dLock` 不能硬编码 `gpu_id // 4 % 2` 和 `max_concurrent_h2d_per_half = 1`，需读取实际 `sysfs`/PCIe 拓扑并实测 H2D 并发拐点 |
| **上游 `vLLM-Omni` 两阶段模式** | `bagel.yaml` 需 30.4+39.2=69.6 GiB（GPU1 仅剩 0.26 GiB，无法承压） | 两张 80 GB 卡各余 40–50 GiB | `vllm_omni_twostage`（4×2-GPU SHM）在 80 GB 上可真实跑通，可补齐其与单阶段及 Crossfade 的完整端到端对照 |

---

## 1. 镜像构建与容器运行规范

### 1.1 宿主机前置检查（上机第一步）

在拉镜像或构建之前，先在 8×A800 宿主机执行以下命令并留档到 `host_preflight.txt`：

```bash
nvidia-smi
nvidia-smi topo -m
nvidia-smi nvlink --status | head -n 40
lscpu | grep -E "Model name|Socket|NUMA"
numactl --hardware
free -h
df -h /dev/shm /tmp /data
docker info | grep -iE "runtimes|default runtime|server version"
```

重点核对 4 项硬指标：
1. **NVIDIA 驱动版本**：`>= 570.x` 可直接运行与 A100 完全一致的 `CUDA 13.0` 镜像；若低于 `570.x`（如 `550/560` 系），走 §1.3 受控降级矩阵。
2. **NVLink 拓扑**：确认 `nvidia-smi topo -m` 中 `GPU0..GPU7` 互连均为 `NV12`（而非 `PHB`/`SYS`），并记下每张卡对应的 `NUMA Affinity`（用于 §5 拓扑 JSON 生成）。
3. **主机内存与 `/dev/shm`**：8 卡 `NumaMirror` + `vLLM-Omni` 2-stage SHM 建议宿主机 RAM `>= 512 GiB`、挂载给容器的 `--shm-size=64g`（或 `--ipc=host` 且宿主 `/dev/shm >= 64 GiB`）。
4. **NVLink Fabric Manager**：确认宿主机 `nvidia-fabricmanager` 服务处于 `active (running)`（否则 8×SXM4 NVSwitch 上 CUDA 初始化或 NCCL P2P 会直接报 `CUDA_ERROR_SYSTEM_NOT_READY`）。

---

### 1.2 主方案：独立可复现 `Dockerfile.a800` 蓝图

为控制跨硬件对比的软件变量，默认严格锁定与 A100 canonical 实验（`BUILD_INFO.json` / `runtime-facts.json`）一致的软件栈：
- **OS / Python**：Ubuntu 24.04（glibc 2.39）+ Python `3.12.3`
- **CUDA / Torch / NCCL**：CUDA `13.0`、`torch==2.13.0+cu130`、`NCCL 2.29.7`（`sm_80`）
- **Serving & ML 栈**：`vllm==0.30.0`、`vllm-omni==0.30.0`、`transformers==5.14.1`、`diffusers==0.40.0`、`accelerate==1.12.0`、`safetensors==0.8.0`、`numpy==2.2.6`
- **编译与系统库**：`cmake >= 3.16`、`g++`（C++17）、`ninja-build`、`pybind11 >= 2.12, < 4`、`libnuma1`、`libnuma-dev`、`libgoogle-gtest-dev`

后续正式实施时，在仓库根目录新增 `Dockerfile.a800`（以下为标准蓝图）：

```dockerfile
# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
ARG TORCH_VERSION=2.13.0
ARG VLLM_OMNI_VERSION=0.30.0
ARG TORCH_CUDA_ARCH_LIST="8.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}

# 1. 系统依赖（含 libnuma.so.1 供 NumaMirror、CMake/Ninja/pybind11、GTest 供 C++ 单测）
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-dev python3-pip python3-venv \
    build-essential cmake ninja-build pkg-config git curl ca-certificates \
    libnuma1 libnuma-dev numactl libgoogle-gtest-dev \
    iproute2 net-tools pciutils \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python

# 2. 锁定与 A100 一致的 PyTorch / vLLM-Omni / Transformers / Diffusers 栈
#    注：vllm / vllm-omni 0.30.0 按目标环境的 PyPI 或内网 wheelhouse 源安装
RUN python3 -m pip install --break-system-packages --upgrade pip setuptools wheel && \
    python3 -m pip install --break-system-packages \
      "pybind11>=2.12,<4" pytest pytest-asyncio pyyaml pillow einops timm scipy pandas \
      "numpy==2.2.6" "safetensors==0.8.0" "accelerate==1.12.0" \
      "transformers==5.14.1" "diffusers==0.40.0" && \
    python3 -m pip install --break-system-packages \
      --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" && \
    python3 -m pip install --break-system-packages \
      "vllm==${VLLM_OMNI_VERSION}" "vllm-omni==${VLLM_OMNI_VERSION}" \
      flash-attn --no-build-isolation

WORKDIR /workspace/Crossfade
COPY . /workspace/Crossfade

# 3. 编译 Crossfade C++17 双平面扩展（_control*.so, _vmm*.so）与 C++ 单测
RUN OUT_DIR=/workspace/Crossfade/build INSTALL_INPLACE=1 bash scripts/build.sh

# 4. 编译 vendored 上游 ovg-project/kvcached CUDA VMM 扩展（Prism 基线必需，要求 torch>=2.10）
RUN cd /workspace/Crossfade/third_party/kvcached && \
    export LIBRARY_PATH="/usr/local/cuda/lib64/stubs:/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}" && \
    export MAX_JOBS=8 && \
    python3 setup.py build_ext --inplace && \
    rm -rf build

ENV CROSSFADE_BUILD_DIR=/workspace/Crossfade/build \
    PYTHONPATH=/workspace/Crossfade:/workspace/Crossfade/third_party/kvcached:/workspace/Crossfade/third_party/tetriserve \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false
```

构建命令：
```bash
docker build -f Dockerfile.a800 \
  --build-arg TORCH_CUDA_ARCH_LIST="8.0" \
  -t crossfade:a800-vllm-omni0.30.0-r1 .
```

> **开发阶段挂载建议**：正式迭代源码时，可将宿主机 `Crossfade/` 代码目录 `-v /path/to/Crossfade:/workspace/Crossfade` 挂入容器，容器内只需执行 `bash scripts/build.sh`（约 5–10 秒）即可热更新 `_control*.so` / `_vmm*.so`，无需重建整层镜像。

---

### 1.3 宿主机驱动版本兼容与受控降级矩阵

| 宿主机 `nvidia-smi` 驱动 | 推荐构建策略 | 关键 `--build-arg` 与注意事项 |
| --- | --- | --- |
| **`>= 570.x`**（与 A100 `570.133.20` 对齐） | **默认主方案（CUDA 13.0）** | 零变动，100% 复刻 A100 软件栈 |
| **`550.x` – `565.x`** | **受控降级（CUDA 12.8 / 12.6）** 或 `cuda-compat-13-0` | 优先尝试在镜像内安装 `cuda-compat-13-0` 并设 `LD_LIBRARY_PATH=/usr/local/cuda/compat:$LD_LIBRARY_PATH` 保留 CUDA 13.0；若驱动不支持 forward-compat，改用 `BASE_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu24.04` + `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128`（确保 `torch >= 2.10.0` 以满足 `third_party/kvcached/setup.py:50` 的 stable ABI 要求，并验证 `vllm-omni 0.30.0` + `flash-attn` wheel 匹配） |
| **`< 550.x`** | **先升级宿主机驱动或使用容器内 `cuda-compat`** | `cuMemCreate`/`cuMemMap` 与 Green Contexts（CUDA 12.4+/13.0）依赖较新驱动；如无法升级，须在 `runtime-facts.json` 明确记录并跳过 Green Context 探针 |

> **版本核验红线**：无论走默认栈还是降级栈，必须在 `runtime-facts.json` 中固化记录实际 `torch.__version__`、`torch.version.cuda`、`vllm.__version__`、`transformers.__version__`、`diffusers.__version__` 与 `nvidia-smi` 驱动版本。

---

### 1.4 备选快速通道：从旧 A100 集群直接迁移原镜像

如果新 8×A800 宿主机驱动 `>= 570.x` 且内网/物理中转方便，最快且与 A100 软件 100% 比特一致的路径是直接迁移旧 Kairos 基础镜像：

```bash
# 1) 在旧 A100 集群导出基础镜像
docker pull 192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2
docker save 192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2 \
  | zstd -T0 -3 -o mllmserve_vllm-omni0.30.0-r2.tar.zst

# 2) 传输至 8xA800 机器并导入
zstd -dc mllmserve_vllm-omni0.30.0-r2.tar.zst | docker load
docker tag 192.168.1.114:30500/jjjkairos/mllmserve:vllm-omni0.30.0-r2 \
  crossfade:a800-base-r2

# 3) 在该基础镜像内挂载 Crossfade 源码并增量编译 _control/_vmm 与 kvcached._C
docker run --rm --gpus all -v /data/src/Crossfade:/workspace/Crossfade crossfade:a800-base-r2 bash -lc '
  cd /workspace/Crossfade
  OUT_DIR=/workspace/Crossfade/build INSTALL_INPLACE=1 bash scripts/build.sh
  cd third_party/kvcached
  LIBRARY_PATH="/usr/local/cuda/lib64/stubs:/usr/lib/x86_64-linux-gnu:${LIBRARY_PATH:-}" \
    python3 setup.py build_ext --inplace && rm -rf build
'
```

---

### 1.5 容器启动标准命令与关键系统坑点

```bash
docker run -it --rm \
  --name crossfade-a800 \
  --gpus all \
  --ipc=host \
  --shm-size=64g \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=1048576:1048576 \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -e NCCL_P2P_DISABLE=0 \
  -e NCCL_NVLS_ENABLE=1 \
  -e NCCL_DEBUG=WARN \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e CROSSFADE_HW_PROFILE=a800_sxm4_80gb \
  -v /data/src/Crossfade:/workspace/Crossfade \
  -v /data/crossfade:/shared/data/CROSSFADE:ro \
  -v /data/crossfade_runs:/runs \
  crossfade:a800-vllm-omni0.30.0-r1 bash
```

**容器参数防踩坑说明（逐条对应源码调用）**：
1. **`--ulimit memlock=-1:-1`（极易踩坑！）**：`NumaMirror::PinCuda()`（`src/crossfade/vmm/numa_mirror.cc:193`）通过 `cuMemHostRegister` 将 `~12.2 GiB × N_numa` 的共享 `memfd` 锁入物理内存；Docker 默认 `memlock` 限额（常为 64 KiB）会导致 `PinCuda` 直接报 CUDA 错误或退化为未 pin 拷贝。
2. **`--cap-add=SYS_PTRACE` / 单容器同 PID 命名空间**：`NumaMirror::AttachProcFd()`（`src/crossfade/vmm/numa_mirror.cc:140`）通过打开 `/proc/<leader_pid>/fd/<leader_fd>` 让同 NUMA 组内的 follower 进程零拷贝挂载同一块 `memfd` 专家镜像；如果默认容器安全策略阻止跨进程访问 `/proc/<pid>/fd`，NUMA 共享镜像会启动失败。
3. **`--ipc=host --shm-size=64g`**：满足 `vllm_omni_twostage`（`SharedMemoryConnector`）以及 PyTorch `multiprocessing` / NCCL SHM 的高并发显存与共享内存需求。
4. **严禁遗留 `NCCL_P2P_DISABLE=1`**：A800 SXM4 必须启用 NVLink P2P（`NCCL_P2P_DISABLE=0`）；同时检查 `src/crossfade/vmm/peer_transport.cc:51` 是否能直接 `dlopen("libnccl.so.2")`，如 conda/venv 下路径特殊，显式传 `-e CROSSFADE_NCCL_LIB=/path/to/libnccl.so.2`。

---

### 1.6 镜像验收门禁（必须 100% 通过后才进入实验）

```bash
cd /workspace/Crossfade

# 1. 全量编译 + C++ 双向隔离门禁 (ldd/nm) + CTest + pytest
bash scripts/test.sh

# 2. 验证 kvcached._C、tetriserve、vllm_omni、libnuma、CUDA 8xA800 可见性
python3 - <<'PY'
import ctypes, torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 8, "Expected 8 GPUs"
names = [torch.cuda.get_device_name(i) for i in range(8)]
mems = [round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 1) for i in range(8)]
print("GPUs:", names[0], "x8, HBM_GiB:", mems)
assert all(m >= 75.0 for m in mems), f"Expected 80GB GPUs, got {mems}"

import kvcached._C, kvcached.vmm_ops
import vllm_omni
from crossfade import control_ext, vmm_ext
assert ctypes.CDLL("libnuma.so.1").numa_available() >= 0
print("ALL RUNTIME & BASELINE EXTENSIONS OK")
PY

# 3. 8 卡 NVLink NCCL P2P 快速连通与带宽核验（确认达到 >140 GB/s 而非退回 PCIe ~10 GB/s）
python3 scripts/calibrate_hw.py --probe --topo-only --out-dir /runs/preflight_topo
```

---

## 2. 模型权重、依赖包与评测数据集拉取清单

### 2.1 推荐宿主机数据目录布局

统一放置在 `/data/crossfade/`（只读挂载到容器 `/shared/data/CROSSFADE:ro`），与旧集群路径结构保持同构，脚本零改路径即可切换：

```text
/data/crossfade/
├── models/
│   ├── BAGEL-7B-MoT/              # Layer 1 必拉 (~27.5 GiB, 锁定 SHA)
│   ├── InternVL-U/                # Layer 1 必拉 (~8.16 GiB, 锁定 SHA)
│   ├── Qwen3-1.7B/                # Layer 2 按需 (~3.5 GiB, MM-Vet 218 Judge)
│   ├── owlv2-base-patch16-ensemble/ # Layer 2 按需 (~0.6 GiB, GenEval)
│   └── clip-vit-large-patch14/    # Layer 2 按需 (~1.7 GiB, MagicBrush CLIP-T/I)
├── vendor/
│   └── internvlu_pkg/             # Layer 1 必拉 (InternVL-U 自定义 pipeline 代码包)
└── bench_root/                    # Layer 1 必拉 (Interleaved-Bench v2 资产)
    ├── suites/
    │   ├── interleaved_bench_v2_bagel.json
    │   └── phase_shift_360s_q080.json
    ├── sources/
    │   ├── burstgpt_1_sample.csv
    │   └── gentd26_lora_request_trace.csv
    └── images/                    # MM-Vet / MagicBrush / MSE-Bench / GenEval 引用图像
```

---

### 2.2 资产清单分层（Layer 1 必拉 / Layer 2 按需）

| 层级 | 资产名称 | HuggingFace Repo ID / 来源 | 锁定 Revision / 规格 | 磁盘估算 | 用途与代码引用位置 |
| --- | --- | --- | --- | --- | --- |
| **Layer 1（必拉）** | **BAGEL-7B-MoT** | `ByteDance-Seed/BAGEL-7B-MoT` | `5019f57d168e5816e8f3f701b17cc816bb7cf24b` | ~27.5 GiB | 主模型（`tight_mot`, `L=28`），`runtime/bagel.py`、`runtime/vllm_bridge.py` |
| **Layer 1（必拉）** | **InternVL-U** | `InternVL-U/InternVL-U` | `f012d760e69712bb47f7d3d09a24280f346cee01` | ~8.2 GiB | 跨架构模型（`bridge_mllm_dit`, `L=20`），`runtime/internvl_u.py` |
| **Layer 1（必拉）** | **`internvlu_pkg`** | 上游 `InternVL-U` 推理包（旧集群 `/shared/data/MORPHSERVE/vendor/internvlu_pkg`） | 与 A100 一致版本 | < 50 MiB | `--vendor-dir` / `INTERNVLU_VENDOR_DIR`，`runtime/internvl_u.py:44-58` |
| **Layer 1（必拉）** | **Interleaved-Bench v2 Suite + 图像** | 旧集群 `bench_root`（来自 MM-Vet、MagicBrush、MSE-Bench、GenEval 四个数据集） | 与 A100 同一份 `suite.json`（保证跨硬件 workload 100% 同源） | ~1–3 GiB | `--suite-json` + `--bench-root`，`bench/cli.py:215-220` |
| **Layer 1（必拉）** | **真实到达 Trace** | `burstgpt_1_sample.csv`（BurstGPT）+ `gentd26_lora_request_trace.csv`（GenTD26） | 位于 `bench_root/sources/` | < 50 MiB | `bench/workloads.py:222-230`（`load_traces`） |
| **Layer 2（按需）** | **Qwen3-1.7B** | `Qwen/Qwen3-1.7B` | 仅需重跑 Table 3 MM-Vet 218 LLM Judge 时拉取 | ~3.5 GiB | MM-Vet 384-tok Judge（`06-evaluation.tex` Table 3） |
| **Layer 2（按需）** | **OWLv2** | `google/owlv2-base-patch16-ensemble` | 仅需重跑 GenEval 自动检测分时拉取 | ~0.6 GiB | GenEval 目标检测打分 |
| **Layer 2（按需）** | **CLIP ViT-L/14** | `openai/clip-vit-large-patch14` | 仅需重跑 MagicBrush CLIP-T / CLIP-I 时拉取 | ~1.7 GiB | 编辑一致性打分 |

> **为什么 Layer 2 默认按需？** A800 与 A100 同属 `sm_80` Ampere 架构，在 Stage-2 中我们默认先跑完 **Bit-Exact SHA256 / SSIM 1.0000 / 贪婪 AR token 100% 一致性 + `batch_invariant_decode` 核验**（无需额外裁判模型）；若审稿或补充表格需要 A800 上独立重算 MM-Vet / GenEval / CLIP 分数，再拉取 Layer 2 即可。

---

### 2.3 双路径拉取与离线 SHA256 校验命令

#### 路径 A：从旧 A100 集群打包迁移（推荐，最快且保证 `suite.json` / `internvlu_pkg` 100% 同源）

```bash
# 在旧集群（或中转机）打包 bench_root + vendor（体积小，必须同源迁移）
tar -I 'zstd -T0 -3' -cf crossfade_bench_and_vendor.tar.zst \
  -C /shared/data/MORPHSERVE vendor/internvlu_pkg bench_root

# 若集群间带宽充足，可直接 rsync 两个模型权重目录（连同 MODEL_MANIFEST.json）
rsync -avP --info=progress2 \
  /shared/data/MORPHSERVE/models/BAGEL-7B-MoT \
  /shared/data/MORPHSERVE/models/InternVL-U \
  user@a800-host:/data/crossfade/models/
```

#### 路径 B：在 8×A800 机器上全新从 `hf-mirror.com` 并行拉取并生成 SHA256 清单

使用仓库自带的纯标准库并发 Range 下载与 LFS SHA256 校验工具 `scripts/fetch_hf.py`：

```bash
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# 1. 拉取并在线校验 BAGEL-7B-MoT（锁定 OSDI '27 SHA）
python3 scripts/fetch_hf.py \
  --repo-id ByteDance-Seed/BAGEL-7B-MoT \
  --revision 5019f57d168e5816e8f3f701b17cc816bb7cf24b \
  --dest /data/crossfade/models/BAGEL-7B-MoT \
  --max-workers 16

# 2. 拉取并在线校验 InternVL-U（锁定 OSDI '27 SHA）
python3 scripts/fetch_hf.py \
  --repo-id InternVL-U/InternVL-U \
  --revision f012d760e69712bb47f7d3d09a24280f346cee01 \
  --dest /data/crossfade/models/InternVL-U \
  --max-workers 16

# 3. 容器启动前离线 SHA256 验收（零外网依赖，校验每个分片与 MODEL_MANIFEST.json）
python3 scripts/fetch_hf.py --verify-offline \
  --dest /data/crossfade/models/BAGEL-7B-MoT \
  --revision 5019f57d168e5816e8f3f701b17cc816bb7cf24b

python3 scripts/fetch_hf.py --verify-offline \
  --dest /data/crossfade/models/InternVL-U \
  --revision f012d760e69712bb47f7d3d09a24280f346cee01
```

> **离线验证补充**：如果使用路径 A 从旧集群拷贝且旧目录里还没有 `MODEL_MANIFEST.json`，在联网节点上跑一次 `scripts/fetch_hf.py --verify-only --repo-id ... --revision ... --dest ...` 即可在不重复下载的前提下生成校验清单。

---

## 3. 分阶段实验矩阵（Motivation 补全 + 80 GB 原生 + 受限配额对照）

### 3.1 科学定位、四条必证主线与 SLO 口径

1. **论文角色与基线形态**：
   - 定位为**可独立成章的「80 GB + 400 GB/s NVLink 硬件泛化与 Motivation 完整证据包」**（基于 `955a3ec` 零调参新引擎），并保留后续视效果扩展为全量替代主表的弹性。
   - 全面采用 `bench/baselines/` 中**严格隔离的真上游基线**——把 `Prism`（真 `ovg-project/kvcached` 2 MiB VMM + KVPR + FCFS）与 `TetriServe`（真 `DiT-Serving/TetriServe` `DynStepScheduler` DP + 步边界抢占）拆开独立对比，叠加 80 GB 可真实存活的 `vLLM-Omni-TwoStage`（4×2 官方 SHM），不再复刻旧版人工拼合的 `Prism+Tetri (WT)`。
2. **必须打穿的四条 OSDI 审稿人主线（每项实验均须挂钩至少一条）**：
   - **主线 M1（400 GB/s NVLink 不消灭 Crossfade，反而放大零调参路由收益）**：1.5 GiB BAGEL KV 跨卡从 PCIe 331–661 ms 降至 NVLink ~10 ms，Eq.(4) 零改超参即自动切换为「NVLink 激进跨卡 State-Ship + Work-Stealing」；且即使互联“无限快”，静态解耦在 Phase-Shift 下依然算力空置、无子步抢占依然击穿 AR SLO。
   - **主线 M2（80 GB 大显存不消灭时间断层与显存墙）**：DiT 步长 vs AR TPOT 时间断层与显存容量无关；在高并发 / 长轮次 `1024²` 编辑 + `b=2/4` VAE 突发下，纯 80 GB 同样自然触顶 OOM，T2（TriPool-VMM + CoW + Scoped-VAE）依然不可替代。
   - **主线 M3（正面堵死两个“高配硬件逃生舱”基线）**：实测在 A100-40GB PCIe 跑不动或变慢的 `vLLM-Omni-TwoStage`（4×2 SHM）与 `TetriServe`（NVLink Ulysses `SP=2/4` 探针与公平实测）。
   - **主线 M4（35/40/12 GiB 同配额控制变量对照）**：锁死可用显存与 A100 对齐，纯净分离出「PCIe → NVLink 18× 互联跃迁」对路由、换页与各 LOO 消融臂的净影响。
3. **SLO 标定与统一实验口径**：
   - **主口径（原生 A800 归一化）**：用 Stage-1 实测空载算子延迟生成 `hw_op_profile_a800.json`，严格延续论文 `κ_ar = 2×`、`κ_dit = 3×` 归一化 SLO，杜绝用慢卡 A100 绝对毫秒给 A800 放水；同时保留全部原始毫秒分位数支持离线横比。
   - **全局锁定参数**：统一 `Guard=OFF`、un-smoothed `dual_trace`（BurstGPT + GenTD26）、60 s warm-up / 150 s steady / 30 s cool-down（`n_steady >= 80`）、`DNF` 定义 `< 95%` 存活率。

---

### 3.2 Stage-1：硬件标定、Motivation 补全与 NVLink SP 探针（Wave 0–1，全必跑，合计 ~3–4 h）

Stage-1 的 8 项均为短探针（总耗时仅 ~3–4 小时），同时产出 Stage-2/3 所需全部校准文件与论文 §3 / Fig. 3 / §6.8 Limitation #2 的完整 A800 实证证据链：

| 编号 | 优先级 | 挂钩主线 | 实验 / 探针项目 | 测量内容与精确规格 | 目标落盘位置（`results_a800/` 下） |
| --- | --- | --- | --- | --- | --- |
| **S1.1** | **P0** | M1, M4 | **8×A800 NVLink 拓扑 & H2D/P2P 实测** | `8×8` NCCL P2P 单对矩阵、1/2/4-pair 并发 NVLink 聚合（对比 A100 4-pair UPI 塌缩至 3.10 GB/s）、1/2/4/8 卡并发 PCIe Gen4 H2D 与实测 NUMA 亲和性；输出 **`hw_topology_a800.json`**（触发**闸门 1**） | `motivation/topology_8gpu_nvlink/hw_topology_a800.json` + `nccl-p2p-nvlink-raw.json` |
| **S1.2** | **P0** | M2, M4 | **单卡空载算子标定（BAGEL + InternVL-U）** | 实测两模型空载 AR TTFT/TPOT（Eager + CG）、DiT 512²/1024² 每步及逐层耗时（验证每层 `CV < 1%`）、VAE 512²/1024² (`b=1,2,4`) 耗时与显存峰值、NVLink NCCL 上下文真实 `R_drv`；输出 **`hw_op_profile_a800.json`** | `motivation/operator_calibration/hw_op_profile_a800.json` |
| **S1.3** | **P0** | M3 | **NVLink Ulysses `SP ∈ {1, 2, 4, 8}` 实测探针** | 实测上游 `vllm-omni 0.30.0` `BagelPipeline`（Turn-0 T2I + Turn-1 多轮 Edit，`512²` & `1024²`）在 400 GB/s NVLink 下的耗时与正确性；输出 **`a800_e2e_scaling_efficiency.json`**（触发**闸门 2**） | `motivation/nvlink_ulysses_sp/a800_sp_probe.json` |
| **S1.4** | **P0** | M1 | **跨互联 Dual-Path 交叉点重测（NVLink vs PCIe/Eth）** | 测 0.44 MiB（InternVL-U bridge）、4.9 MiB（BAGEL T0）、1.0–1.95 GiB（BAGEL T3 KV）在 NVLink（1–4 并发流）下 State-Ship 耗时 vs 28L 异步 H2D Morph 耗时，与 A100 PCIe/Ethernet 叠画证明单一物理公式跨 `1.12 → 10.6 → 180 GB/s` 三档互联自适应 | `motivation/topology_8gpu_nvlink/singlehop-crossover-nvlink.json` |
| **S1.5** | **P0** | M2 | **80 GB 原生显存并发墙（加码至 8-turn & `b=4`）** | 单卡 A800 80 GB 跑 `BAGEL` `1024²` **`4-turn` 与 `8-turn` Chained Edit** × 并发 `C ∈ {1, 2, 4, 8, 12, 16, 24, 32}`（No-CoW vs CoW）× VAE `b ∈ {1, 2, 4}`；精确定位纯 80 GB OOM 临界并发 `C*` 供 S2.2 反推负载 | `motivation/memory_concurrency_wall/mot-concurrency-80gb.json` |
| **S1.6** | **P0** | M2 | **时间粒度断层 + CG/sublayer 抢占 + Green Context** | 重测 A800 DiT step/layer 断层、4-arm 128-tok 抢占（FCFS / Step-1tok / Step-WT / Uncoalesced `B=1` / Coalesced `B=2`）、`B=1..8` AR 合并微批、108-SM Green Context 切分，**并将 CUDA-Graph AR + sublayer / per-CFG-branch 抢占列为 P0**（直接补强 §6.8 Limitation #2） | `motivation/temporal_preemption_and_green_ctx/a800_temporal_chasm.json` |
| **S1.7** | **P0** | M2 | **VMM 句柄粒度扫频与 500-Cycle Churn** | A800 80 GB 跑 `2..256 MiB` VMM `cuMemCreate/Map` 扫频（4 / 8 / 16 GiB 块）+ `TriPoolVMM` carve/coalesce 500 周期稳态压测 | `motivation/vmm_granularity/vmm-bench-a800.json` |
| **S1.8** | **P0** | M3 | **上游 `vLLM-Omni` 两阶段 SHM 剖析（80 GB）** | 实测 `bagel.yaml`（2-GPU Stage-0 Thinker + Stage-1 DiT）在 80 GB 上的真实显存余量与 `/dev/shm` 序列化停顿，与 Crossfade NVLink 直传对比 | `motivation/baseline_oom_and_twostage_shm/vllm_omni_2stage_80gb.json` |

---

### 3.3 Stage-2：原生 80 GB 高负载主实验（分层基线配比，含原生 80 GB T1+T3 LOO）

为避免低价值重复跑导致机时爆炸，Stage-2 采用**「主图/Phase-Shift 全拉满，敏感性 4 强精简」**的精准基线配比：

| 编号 | 优先级 | 挂钩主线 | 实验套件与负载规格 | 对比策略 / 消融臂 | Run 数 | 目标落盘位置（`results_a800/` 下） |
| --- | --- | --- | --- | --- | --- | --- |
| **S2.1** | **P0** | M1, M2, M3 | **80 GB Offered-Load Rate Scale（`BAGEL`, `b=1`）**：同源 `Interleaved-Bench v2` Suite，7 点网格 `q ∈ {0.25, 0.40, 0.60, 0.80, 1.10, 1.40, 1.80}` RPS（保留 A100 四锚点；若 `1.80` 处 Crossfade 仍 `>50%` SLO 则补 `2.20`）+ 1 个主展示点（预计 `q=0.60` 或 `0.80`）补 3-seed `{2026,2027,2028}`（4 强 × 额外 2 seed） | **7 强全跑**：`Crossfade`, `Prism`, `TetriServe`, `vLLM-Omni (8×1)`, `vLLM-Omni-TwoStage (4×2)`, `Mono-KVSwap`, `Static-Fis.+Swap (4U:4G)`；外加 `Mono-DP` 跑 3 代表点 (`0.40, 1.10, 1.80`) | **60** | `rate_scale/bagel_80gb/<sha>_a800/` |
| **S2.2** | **P0** | M2 | **纯 80 GB 自然撞显存墙高压测试（无 `--quota-gib`）**：由 S1.5 临界 `C*` 反推高并发 QPS（2 个 QPS 点）× **6–8 轮 `1024²` Chained-Edit + `b=2` VAE**（触发**闸门 3** 预检确保基线真实 OOM / 重度 swap） | **8 组（T2 聚焦）**：`Crossfade`, `no_vmm`, `no_scoped_vae`, `no_cow`, `Prism`, `TetriServe`, `Mono-KVSwap`, `vLLM-Omni` | **16** | `ablation_study/bagel_80gb_b2_vae/<sha>_a800/` |
| **S2.3** | **P0** | M1, M3 | **80 GB 360 s Online Phase-Shift**：高负载（取 A800 `~0.85×` 饱和点，约 `q=1.10`），`AR80:DiT20 → AR20:DiT80 → AR50:DiT50` | **8 组拉满**：`Crossfade`, `Prism`, `TetriServe`, `vLLM-Omni`, `vLLM-Omni-TwoStage`, `Static-4U4G+Swap`, `Static-6U2G+Swap`, `Static-2U6G+Swap` | **8** | `other/phase_shift_and_think/phase_shift_360s_80gb/` |
| **S2.4** | **P0** | M1 | **80 GB 跨架构 `InternVL-U` 高 QPS + 路由消融**：`q ∈ {1.60, 2.40, 3.20}` RPS（`num_sessions` 按 220 s 稳态放大至 `288/384/480`） | **6 组**：`Crossfade`, `no_dual_path`, `Prism`, `TetriServe`, `Mono-DP`, `Static-Fis.+Swap` | **18** | `other/internvl_u/a800_80gb/` |
| **S2.9** | **P0** | M1, M2 | **原生 80 GB T1+T3 完整 LOO 消融**：取 S2.1 主展示点（如 `q=0.80`），重点量化时间抢占、队列调度及 NVLink 下的 `no_dual_path` / `no_work_stealing` 掉点（`crossfade` 复用 S2.1） | **7 额外消融臂**：`no_substep_preempt`, `step_preempt_only`, `no_ar_coalesce`, `no_queue_sched`, `no_dual_path`, `no_work_stealing`, `no_loopback` | **7** | `ablation_study/bagel_80gb_t1t3_loo/<sha>_a800/` |
| **S2.8** | **P0** | M2 | **A800 Bit-Exact & BI-Triton 一致性核验**：`BAGEL`（80 GB 常驻 + 35 GiB 28/28L 主动 Morph）与 `InternVL-U`（80 GB + 12 GiB 20/20L）`B=1` 图像 SHA256 / `SSIM=1.0000` / AR 0 diff + `B=1..8` `batch_invariant_decode` 零漂移与延迟开销（**不拉 Layer 2 质量裁判模型**） | `Crossfade` vs `Mono-DP`（cuBLAS & BI-Triton） | ~0.5 h | `other/exactness/a800_parity/` |
| **S2.5** | **P1** | M1, M2 | **80 GB Online SLO Scale 敏感性**：取 S2.1 主展示点，5 档 `(κ_ar, κ_dit) ∈ {(1.8,2.0), (2.0,2.5), (2.0,3.0)[复用], (2.5,3.5), (3.0,4.0)}` | **4 强精简**：`Crossfade`, `Prism`, `TetriServe`, `Static-Fis.+Swap` | **16** | `slo_scale/bagel_80gb/<sha>_a800/` |
| **S2.6** | **P1** | M1, M2 | **80 GB Bursty Gamma 到达扫频**：取 `~0.8×` 饱和点（如 `q=0.40`），`Gamma(CV ∈ {1.0, 2.0, 4.0, 6.0})` | **4 强精简**：`Crossfade`, `Prism`, `TetriServe`, `Static-Fis.+Swap` | **16** | `bursty_cv/bagel_80gb/<sha>_a800/` |
| **S2.7** | **P1** | M2 | **80 GB Think-Time 扫频（Swap vs Recompute）**：`think ∈ {0, 5, 15, 30} s` | **5 组**：`Crossfade (cost_aware)`, `kv_always_swap`, `kv_recompute`, `Prism`, `Mono-KVSwap` | **20** | `other/phase_shift_and_think/think_time_80gb/` |

---

### 3.4 Stage-3：受限配额控制变量对照与零冗余 T2+T3 LOO（主线 M4）

锁死 `--quota-gib` 与 A100 一致，纯净剥离 PCIe → NVLink 18× 互联跃迁的净效应；LOO 与原生 80 GB（S2.9）严格零冗余分工：

| 编号 | 优先级 | 挂钩主线 | 实验套件与配额负载 | 对比策略 / 消融臂 | Run 数 | 目标落盘位置（`results_a800/` 下） |
| --- | --- | --- | --- | --- | --- | --- |
| **S3.1** | **P0** | M4, M1 | **`BAGEL` 35 GiB 硬配额 Rate Scale**：`--quota-gib 35.0`，`q ∈ {0.20, 0.40, 0.80, 1.10}`（与 A100 完全同 QPS 点） | **5 强**：`Crossfade`, `Prism`, `TetriServe`, `Mono-KVSwap`, `Static-Fis.+Swap` | **20** | `rate_scale/bagel_35gib/<sha>_a800/` |
| **S3.2** | **P0** | M4, M1, M2 | **`BAGEL` 35 GiB `q=0.80` T2+T3 完整 9 臂 LOO**：重点对比 NVLink 下 `no_dual_path`/`no_work_stealing` 与 T2 内存臂掉点（`crossfade` 复用 S3.1） | **8 额外消融臂**：`no_vmm`, `no_scoped_vae`, `uniform_2mib`, `no_cow`, `no_pacer_only`, `no_numa_only`, `no_dual_path`, `no_work_stealing` | **8** | `ablation_study/bagel_35gib_q080_loo/<sha>_a800/` |
| **S3.3** | **P0** | M4 | **`BAGEL` 40 GiB 等效配额 3-QPS 控制变量对照**：`--quota-gib 40.0`，`q ∈ {0.40, 0.80, 1.10}`（与 A100-40GB 同显存直比；**不重复跑 9 臂 T1 LOO**，已由 S2.9 覆盖） | **5 强**：`Crossfade`, `Prism`, `TetriServe`, `Mono-KVSwap`, `Static-Fis.+Swap` | **15** | `rate_scale/bagel_40gib_ctrl/<sha>_a800/` |
| **S3.4** | **P1** | M4, M2 | **`InternVL-U` 12 GiB 紧配额共分页对照**：`--quota-gib 12.0`，`q ∈ {0.50, 1.20}`（16 MiB VLM+DiT 共分页 + NVLink 0.44 MiB bridge） | **6 组**：`Crossfade`, `no_dual_path`, `Prism`, `Static-Fis.+Swap`, `Naive-Offload`, `Graceful-Adm` | **12** | `other/internvl_u/a800_12gib/` |

---

### 3.5 波次排期、精确机时预算与三大 Go/No-Go 熔断闸门

#### 精确机时预算表（按单 run 均值 ~8–9 min 估算，总预算落于 3–5 天独占机时）

| 波次 | 包含实验 | 规模 | 预计纯 GPU 耗时 | 阶段交付物 |
| --- | --- | --- | --- | --- |
| **Wave 0** | 镜像验收（§1.6）+ 1-GPU 双模型冒烟 + **S1.1, S1.2, S1.3** | 3 项标定探针 | **~1.5–2 h** | 锁定 `hw_topology_a800.json` / `hw_op_profile_a800.json` / `a800_e2e_scaling_efficiency.json`（过**闸门 1 & 2**） |
| **Wave 1** | **S1.4, S1.5, S1.6, S1.7, S1.8** | 5 项 Motivation | **~1.5–2 h** | 完整 A800 Motivation 证据包 + S2.2 临界并发 `C*` |
| **Wave 2a（首批 24h P0 主图）** | **S2.1 + S2.2 + S2.3 + S2.4 + S2.9 + S2.8** | **109 runs + Exactness** | **~15–17 h** | 原生 80 GB 全部主表/主图 + 80 GB 撞墙 + Phase-Shift + InternVL-U + T1/T3 LOO + Bit-Exact（过**闸门 3**） |
| **Wave 2b（P0 控制变量）** | **S3.1 + S3.2 + S3.3** | **43 runs** | **~6–7 h** | 35/40 GiB NVLink vs PCIe 控制变量对照 + T2/T3 完整 LOO |
| **Wave 3（P1 敏感性补全）** | **S2.5 + S2.6 + S2.7 + S3.4** | **64 runs** | **~9–10 h** | SLO Scale / Bursty Gamma / Think-Time / InternVL-U 12 GiB + 封版 `A800_LOCK.sha256.json` |
| **合计** | **Stage-1 + Stage-2 + Stage-3 全量** | **216 runs + 8 探针** | **~33–38 h** | 完整可独立成章的 8×A800-80GB NVLink 账本 |

#### 三大 Go/No-Go 硬熔断闸门与批次卫生规范

1. **闸门 1（Wave 0 — NVLink 健康熔断）**：S1.1 若测得单对 GPU-GPU P2P `< 120 GB/s` 或 `nvidia-smi topo -m` 非 `NV12`，**立即中止流程排查**（检查 `nvidia-fabricmanager`、`NCCL_P2P_DISABLE`、`CROSSFADE_NCCL_LIB`），严禁带着退化 PCIe 互联进入 Stage-2。
2. **闸门 2（Wave 0 — TetriServe NVLink SP 分叉拍板）**：S1.3 完成后立即根据实测 JSON 决策——若 `SP=2/4` 在 `1024²` 多轮编辑确有正加速且无报错，先完成 §5.5 分支 A 多卡 SP 改造再放行 Stage-2/3 的 TetriServe；否则直接锁定分支 B 实测 `SP=1` 曲线继续。
3. **闸门 3（Wave 2a — S2.2 纯 80 GB 撞墙预检）**：开跑 S2.2 全套 8 组前，先用 `Mono-DP` 或 `Prism` 单跑 1 次验证所选 `6–8 轮 1024² + b=2 VAE + QPS` 组合在纯 80 GB 下**确实触发显存墙（出现 OOM 或重度 swap）**；若未触顶，先上调并发/轮数再跑满 8 组，防止浪费机时。
4. **批次卫生硬规范**：
   - 所有集群实验由统一串行 batch 脚本驱动，**每个 run 结束自动校验**：`nvidia-smi --query-compute-apps=pid --format=csv,noheader` 为空且 8 张卡空闲显存均 `> 98%`（如有僵尸 `vllm` / `mp` 子进程先清理再进入下一 run）。
   - 全流程启用 `--skip-existing` 断点续跑，并按 Wave 2a → 2b → 3 顺序落盘，确保前 24 小时结束即可交付完整主结果、随时可安全截断。

---

## 4. 实验数据与 A100 的防冲突隔离规范

### 4.1 物理目录隔离（严禁写入 `results/`）

现有 A100 OSDI '27 账本位于 `Crossfade/results/`，由 `results/BASELINE_LOCK.sha256.json` 全量锁定，并被 `../Crossfade-Writing/scripts/build_ssot.py` 只读消费。A800 所有实验产物一律落盘在**顶层独立兄弟目录 `Crossfade/results_a800/`**，内部复用相同的 6 分类结构，便于未来按需接入论文脚本而不产生任何路径碰撞：

```text
Crossfade/
├── results/                       # [只读锁定] A100-PCIE-40GB OSDI '27 canonical 账本（禁止 A800 写入！）
│   ├── BASELINE_LOCK.sha256.json
│   └── ...
└── results_a800/                  # [新建隔离] 8×A800-80GB SXM4 NVLink 专属实验账本
    ├── README.md                  # A800 指标索引与硬件/软件摘要
    ├── A800_LOCK.sha256.json      # A800 独立 SHA256 锁定清单
    ├── calibration/               # 全局标定黄金基线
    │   ├── hw_topology_a800.json
    │   ├── hw_op_profile_a800.json
    │   └── a800_e2e_scaling_efficiency.json
    ├── motivation/                # S1.1–S1.8
    ├── rate_scale/                # S2.1, S3.1, S3.3
    ├── slo_scale/                 # S2.5
    ├── bursty_cv/                 # S2.6
    ├── ablation_study/            # S2.2, S2.9, S3.2
    └── other/                     # S2.3, S2.4, S2.7, S2.8, S3.4
```

### 4.2 五件套 Provenance 与文件命名硬规则

1. **每批次目录强制携带 `provenance/` 五件套**：
   - `BUILD_INFO.json`：git commit SHA、dirty 状态、容器镜像 digest、`CROSSFADE_HW_PROFILE`
   - `runtime-facts.json`：8 张 GPU 名称/UUID/显存/驱动版本、`nvidia-smi topo -m` 原始输出、`numactl --hardware`、Python/PyTorch/CUDA/vLLM-Omni/NCCL/transformers/diffusers 精确版本号
   - `hw_topology.json`：本批次实际传入的 `TopologySpec` 快照（NVLink + PCIe H2D + NUMA 映射）
   - `hw_op_profile.json`：本批次实际使用的 `OperatorSloProfile` 及派生 `2×`/`3×` SLO 阈值
   - `memory-summary.json`：各策略峰值 NVML / PyTorch reserved / VMM pool / Host Shmem 汇总
2. **目录命名带硬件与提交标签**：如 `bagel_80gb/<short_sha>_a800/`、`bagel_35gib/<short_sha>_a800/`，即使未来合入对比脚本也绝不会与 `bagel_40gb/3e40884_osdi27_final/` 混淆。
3. **JSON Schema 硬件字段标记**：在 `RunReport.meta` 中自动写入 `"hw_profile": "a800_sxm4_80gb"`、`"gpu_name": "NVIDIA A800-SXM4-80GB"`、`"interconnect": "nvlink_nvswitch"`、`"slo_profile_source": "hw_op_profile_a800.json"`。

### 4.3 运行时、`.gitignore` 与 `Crossfade-Writing` 三重防误写守卫

1. **运行时路径守卫**：在 `bench/cli.py` 与 `bench/baselines/runner.py` 增加启动前校验——若检测到当前 GPU 名称包含 `A800`（或总显存 `> 60 GiB`）且 `--out-dir` 落在 `Crossfade/results/` 内，**直接抛 `ValueError` 拒绝启动**（除非显式传入 `--allow-overwrite-a100-results`，默认严禁）。
2. **`.gitignore` 同步**：在 `Crossfade/.gitignore` 追加 `results_a800/raw/`（与现有 `results/raw/` 对齐），严禁提交 `*.log`、`*.nsys-rep`、`*.sqlite`、`vllm_logs_*` 或临时图像输出。
3. **A100 账本完整性校验**：每次在 A800 提交新数据前，运行独立校验脚本验证 `results/BASELINE_LOCK.sha256.json`（确认 `results/` 0 改动）并更新 `results_a800/A800_LOCK.sha256.json`；`Crossfade-Writing/scripts/build_ssot.py` 维持只读 `../Crossfade/results/`，等 A800 数据定稿需要上论文图表时再显式扩展读取路径。
4. **Git 分支建议**：源码适配在独立分支 `feat/a800-sxm4-nvlink` 开发并通过 `bash scripts/test.sh` 回归后合并，避免把未验证的临时调试脚本直接推进 `main`。

---

## 5. 源码适配清单（精确到文件、符号与改造设计）

下面按优先级（**P0 阻塞上机** → **P1 80 GB/NVLink 物理保真** → **P2 条件分支与工具完备**）列出全部源码适配点。所有改造必须保持 `scripts/test.sh`（双向 `ldd` 隔离 + `cf_alloc`/`cf_free` 导出 + CTest + AST 隔离测试 + pytest）100% 绿灯。

### 5.1 【P0】CLI / 配置 / 在线 SLO 全链路贯通（消除 A100 硬编码）

当前 `bench/cli.py`、`bench/baselines/runner.py`、`runtime/orchestrator.py` 与 `runtime/fleet.py` 存在多处 A100 硬编码默认值，上机前必须优先打通：

| 目标文件与精确位置 | 现状问题 | 具体改造方案 |
| --- | --- | --- |
| `bench/metrics.py:18-78` | `OperatorSloProfile` 仅有硬编码 A100 默认值与 `from_dict`，缺少 `from_json` | 新增 `OperatorSloProfile.from_json(path: Path)`（兼容 `calibrate_hw.py` 输出的 `{"operator_profile": {...}}` 与裸 dict 两种格式） |
| `bench/policies.py:58-95` | `build_policy()` 接收 `tpot_slo_ms` 但**未接收 `ttft_slo_ms`**，也未透传 `max_concurrent_h2d_per_half` 与 `transient_va_gib` | 扩展 `build_policy()` 参数：`ttft_slo_ms: float | None = None`、`max_concurrent_h2d_per_half: int = 1`、`transient_va_gib: int = 16`、`vmm_super_pool_mib` 等；确保 `PreemptConfig(mode="layer_chunk", tpot_slo_ms=..., ttft_slo_ms=...)` 同步接管 A800 校准值 |
| `bench/cli.py:95, 135-172, 221, 258-288` | (1) 第 95 行写死 `TopologySpec.a100_default()`；(2) 第 221 行写死 `OperatorSloProfile()`；(3) 第 264 行只传了 `tpot_slo_ms`，漏传 `ttft_slo_ms`（导致在线 `orchestrator.py:871` 仍用 A100 `250.0 ms`）；(4) 无防误写 `results/` 守卫 | 新增 CLI 参数：`--topology-json`、`--op-profile-json`、`--max-concurrent-h2d`、`--vmm-va-gib`、`--hw-profile`、`--vae-batch-size`；构造 `topo = TopologySpec.from_json(...)` 并传入 `run_single_experiment(..., topology=topo, profile=prof)`；同时传入 `ttft_slo_ms=prof.ar_ttft_slo_ms(k=args.ar_k, model_family=args.model)`；启动前执行 `results/` 防误写检查并自动落盘 `provenance/` |
| `bench/baselines/runner.py:116-247` | (1) 无 `--op-profile-json` 参数，所有 baseline 都用 `OperatorSloProfile()` 默认 A100 SLO；(2) 无 `--kvcached-va-gib` / `--reserve-mib` / `--hw-profile` 透传 | 新增 `--op-profile-json`、`--topology-json`、`--kvcached-va-gib`、`--reserve-mib`、`--hw-profile`，统一加载 `prof = OperatorSloProfile.from_json(...)` 并传给 `run_isolated_baseline(..., profile=prof)`，补齐 `results/` 守卫与 `provenance/` 落盘 |
| `runtime/config.py:58-132, 199-243` | (1) `TopologySpec` 仅有 `a100_default()`；(2) `ClusterConfig.to_cpp_router_config()` 第 238 行写死 `max_concurrent_h2d_per_half=1`；(3) `TopologySpec.numa_node_of()` 第 87 行写死 `half_group_id % 2` | (1) 新增 `TopologySpec.a800_sxm4_default(num_gpus=8, gpus_per_node=8)`；(2) 为 `TopologySpec` 增加可选字段 `interconnect_type: str = "pcie"`（`"pcie"` \| `"nvswitch"`）、`gpu_to_numa: tuple[int, ...] = ()`、`gpu_to_h2d_group: tuple[int, ...] = ()`、`nvswitch_agg_cap_gbps: float = 0.0`（保留 `inter_node_bw_gbps`/`inter_node_cap_gbps` 供未来多机 IB/RoCE 使用）；(3) `ClusterConfig` 新增 `max_concurrent_h2d_per_half: int = 1` 并透传给 `to_cpp_router_config()` 与 `fleet.py` |
| `runtime/fleet.py:272-279, 634, 825` & `runtime/orchestrator.py:607` | (1) `fleet.py:279` 写死 `H2dLock(topo, max_concurrent_per_half=1, ...)`；(2) `fleet.py:278` 读旧变量 `KAIROS_TRANSFER_DIR`；(3) 未显式传 `topology` 时默认退回 `a100_default()` | `fleet.py:279` 改为读取 `cfg.max_concurrent_h2d_per_half`（当 `max_concurrent_h2d_per_half <= 0` 或 `>= len(grp_gpus)` 时跳过无意义锁竞争）；`eff_lock_dir` 优先读 `CROSSFADE_TRANSFER_DIR` 再兼容 `KAIROS_TRANSFER_DIR` |

---

### 5.2 【P1】C++17 控制面拓扑模型与 NVSwitch / 多 NUMA 物理保真

**现状诊断**：查看 `include/crossfade/control/topology_atlas.h`、`src/crossfade/control/topology_atlas.cc` 和 `src/crossfade/control/cluster_router.cc`：
1. `ClusterTopology::FromMeasurements`（`topology_atlas.cc:29-77`）把节点内 GPU 硬切为 2 个 `PcieHalfGroup`（`half_sz = gpn / 2`），且 `numa_node = gi % 2`，把节点内 P2P 硬分为 `kIntraHalf` 与 `kInterSocket` 两层竞争域（`cluster_router.cc:181-188`）。
2. 在 **8×A800 SXM4 NVSwitch** 上：
   - **P2P 维度**：8 张 GPU 全互联在同一 NVSwitch Fabric 上（任意 `(s, d)` 均为 NV12 ~180 GB/s 单向，**不存在跨 Socket UPI 塌缩**；且节点内并发 P2P 共享的是 NVSwitch 聚合上限，而不是两个独立 PCIe 半节点）。
   - **H2D 与 NUMA 维度**：Host-to-Device 依然走 PCIe Gen4 Root Complex，且双路/四路 AMD EPYC 或 Intel Xeon 宿主机常见 2-NUMA（0-3 / 4-7）或 4-NUMA（NPS4: 0-1 / 2-3 / 4-5 / 6-7），**P2P 互联域与 H2D/NUMA 域在 SXM4 上是解耦的**！

**精确改造方案（完全向下兼容现有 C++ 单测与 `A100Pcie8GpuDefault()`）**：
- **`include/crossfade/control/topology_atlas.h` & `src/crossfade/control/topology_atlas.cc`**：
  1. 在 `ClusterTopology` 中新增：
     - `bool flat_intra_node_p2p = false;`（NVSwitch 节点设为 `true`）
     - `double intra_node_flat_p2p_cap_gbps = 0.0;`（NVSwitch 聚合带宽上限，如实测 `~800–1,400 GB/s`）
     - 保留原有 `half_groups`（语义升级为通用 **H2D / NUMA 域分组**，支持任意组数，如 2 组或 4 组，不再写死 `gi % 2`），新增静态工厂 `ClusterTopology::FromCustomLayout(...)`（接收 `gpu_to_h2d_group`、`gpu_to_numa`、`p2p_bw_matrix`、`flat_intra_node_p2p`、`intra_node_flat_p2p_cap_gbps`）以及 `ClusterTopology::A800Sxm48GpuDefault()`。
  2. 修改 `ClusterTopology::Tier(src_gpu, dst_gpu)`：当 `SameNode(src_gpu, dst_gpu)` 且 `flat_intra_node_p2p == true` 时，**节点内任意两卡统一返回 `FabricTier::kIntraHalf`**（不触发 `kInterSocket` 限制与跨 Socket 惩罚），`PeerCandidates()` 自动等价对待全节点 7 张 peer 卡；跨节点仍返回 `FabricTier::kInterNode`（天然兼容未来多机 IB/RoCE）。
  3. 修改 `ClusterTopology::EffectiveP2pGbps(...)`：当 `flat_intra_node_p2p == true` 且 `tier == kIntraHalf` 时，使用 `intra_node_flat_p2p_cap_gbps / concurrent_intra_node` 与单对实测带宽 `p2p_bw_gbps[src][dst]` 取 `min`。
- **`src/crossfade/control/cluster_router.cc:177-253`**：
  - 当 `topology_.flat_intra_node_p2p` 为 `true` 时，`BeginP2pTransfer` / `EndP2pTransfer` / `ActiveP2pLocked` 按 `topology_.NodeOf(src_gpu)`（整节点 NVSwitch 域）而非 `HalfGroupIdOf(src_gpu)` 统计并发 P2P 流数 `active_intra_half_p2p_`；`BeginH2dTransfer` / `H2dTimeline` 依然按 `HalfGroupIdOf(gpu_id)`（真实 PCIe Root/NUMA 域）独立建模！
- **`src/crossfade/control/bindings.cc:76-114`**：
  - 暴露 `flat_intra_node_p2p`、`intra_node_flat_p2p_cap_gbps`、`a800_sxm4_8gpu_default` 与 `from_custom_layout`，保持原有 `a100_pcie_8gpu_default` 和 `from_measurements` 签名零变动。

---

### 5.3 【P1】C++17 VMM 跨进程 `H2dLock` 并发度与 NCCL 查找路径修复

| 目标文件与精确位置 | 现状问题 | 具体改造方案 |
| --- | --- | --- |
| `src/crossfade/vmm/numa_mirror.cc:264-292` & `include/crossfade/vmm/numa_mirror.h:64-86` | **隐藏 Bug**：`H2dLock::AcquireFlock()` 只打开单一路径 `pcie_half_<gid>.lock` 并执行排他 `flock(fd, LOCK_EX)`！即使在 `H2dLock` 构造函数传入 `max_concurrent_per_half = 2`（例如 A800 SXM4 双 PCIe Root 允许 2 路 H2D 并发），跨进程模式仍会被强行串行成 `1`！ | 当 `max_concurrent_ > 1` 时，将跨进程锁升级为**槽位轮询文件锁**（`pcie_half_<gid>_slot_0..K-1.lock`，先非阻塞 `LOCK_EX \| LOCK_NB` 抢占空闲槽位，全部满槽时回退阻塞在 `slot_(gpu_id % K)` 或基于 POSIX named semaphore `sem_open`）；`max_concurrent_ == 1` 保持原单文件行为零回归 |
| `runtime/vmm.py:481-528` | `H2dLock` Python 封装默认 `max_concurrent_per_half=1`，`gpu_to_group` 调用 `topology.half_group_id(g)` | 确保 `topology.half_group_id(g)` 读取动态 `gpu_to_h2d_group`（若配置），并将 `max_concurrent_per_half` 透传到底层 `_vmm.H2dLock` |
| `src/crossfade/vmm/peer_transport.cc:51-63` | 仅搜索系统 `libnccl.so.2` 与 `/usr/local/lib/python3.{10,11,12}/dist-packages/nvidia/nccl/lib/libnccl.so.2` | 补充搜索 `torch` 同级 `site-packages/nvidia/nccl/lib/libnccl.so.2` 或通过 Python `fleet.py` 在 `PeerTransport.create_nccl` 时自动探测 `nvidia.nccl` 包路径并作为 `hint_lib_path` 传入，避免 venv/conda 容器报 `dlopen libnccl.so.2 failed` |

---

### 5.4 【P1】80 GB 高并发显存、VA 空间与 Baseline 参数适配

| 目标文件与精确位置 | 现状问题 | 具体改造方案 |
| --- | --- | --- |
| `runtime/config.py:148` & `runtime/memory.py:381` | (1) `VmmConfig.transient_va_gib = 16`（80 GB 上 `b=2/4` VAE 或高并发 Arena-2 临时显存可能触及 16 GiB VA 上限）；(2) `memory.py:381` 离线 fallback 写死 `40 * 1024 * MIB` | 80 GB 环境下允许通过 `--vmm-va-gib` 调大 `transient_va_gib`（如 `32` 或 `48` GiB，仅占虚拟地址不占物理 HBM，几乎零开销）；`memory.py` 保留实时 `torch.cuda.get_device_properties` 检测，并将 fallback 改为读取配置或按环境变量覆盖 |
| `runtime/fleet.py:100-112` | `should_use_lazy_host_mirror(cfg)` 在无配额 (`gpu_memory_quota_mib=None` & `allow_overflow=True`) 时延迟建立 24.6 GiB 主机专家镜像 | 核对在 80 GB 高压 `b=2` VAE 场景下 lazy mirror 按需物化路径（`memory.py:538, 589`）的耗时与正确性，在 Stage-1/2 中明确区分 `lazy_host_mirror=True`（80 GB 原生）与 `False`（35/40 GiB 硬配额） |
| `bench/baselines/prism.py:79-105, 453` | (1) `KvcachedBalloonPool` 默认 `max_va_gib = 16.0`（在 80 GB 高并发下会人为限制 Prism 最多缓存 16 GiB KV，对 Prism 不公平！）；(2) `reserve_mib` 写死 `1408.0` / `512.0` | 当无配额运行于 80 GB GPU 时，按 `max(16.0, total_gib * 0.65)`（约 `48–52 GiB`）自动放大 `kvcached_va_gib` 并允许 CLI `--kvcached-va-gib` 覆盖；同步支持在 `kvcached_store.py` 校验 `slot_va_mib=2048` 下最大 slot 数（默认 `16 GiB / 2 GiB = 8` 个会话槽位在 80 GB 高并发下明显过小，需按 VA 同步扩到 `24–32` 槽位！） |
| `bench/baselines/harness.py:61`、`monolithic.py:75`、`static_fission.py:157`、`tetriserve.py:74`、`vllm_omni.py:58` | 5 个 baseline 的 `reserve_mib` 均为 A100 经验常数（`1280` / `1408 MiB`） | 在 Stage-1.2 实测 A800 80 GB + 驱动 570 + NVLink NCCL 的真实 CUDA/NCCL context 占用（NVLink NCCL 8-rank communicator buffer 通常略高于 PCIe），通过 `--reserve-mib` / `BL_VLLM_OMNI_RESERVE_MIB` 统一校准受限配额（35/40/12 GiB）下的公平可用显存 |
| `bench/baselines/vllm_omni.py:737-799` | 原 A100 主要跑 `bagel_single_stage.yaml`（8×1），`bagel.yaml`（4×2）在 40 GB 上 OOM | 在 80 GB 上验证并开放 `vllm_omni_twostage`（4×2-GPU）端到端测试；确认 `bagel.yaml` 的 `gpu_memory_utilization` 与端口/GPU 映射在 8×A800 下无冲突 |
| `runtime/bagel.py`、`bench/baselines/vanilla_models.py:1319`、`bench/cli.py`、`bench/baselines/runner.py` | 当前 `HEAD` 中 `vanilla_models.py:1319` 硬编码 `num_images_per_prompt=1`，`BagelBackend` 亦无 `vae_batch_size` 开关，无法直接执行 S2.2 的 `b=2` VAE 集群压测 | 在 `BagelBackend` 与 `VanillaBagelExecutor` 两端**对称透传 `vae_batch_size`（支持 `b ∈ {1, 2, 4}`）**，由 `cli.py` 与 `baselines/runner.py` 统一接管 `--vae-batch-size`；同时在 `bench/workloads.py` 新增 S2.2 专用的 6–8 轮 `1024²` Chained-Edit Suite 构造辅助函数 |

---

### 5.5 【P2 / 条件触发】TetriServe NVLink Ulysses `SP>1` 两分支适配设计

**现状**：`bench/baselines/tetriserve_bridge.py:30-54` 将 `SP=2,4,8` 写死为 `_UNAVAILABLE_SENTINEL_S = 1e6`，且 `bench/baselines/tetriserve.py:398-420` 的执行器仅向单张 GPU（`exec_gpu`）发送 `RUN_DIT`。

执行完 **Stage-1 S1.3（NVLink Ulysses SP 探针）** 后按实测结果二选一：
- **分支 A（若实测上游 `vllm-omni 0.30.0` `BagelPipeline` 在 NVLink 下同时满足：① Turn-0 T2I 与 Turn-1 多轮编辑均正确无错，且 ② `SP=2` 或 `SP=4` 在 `1024²` 上较 `SP=1` 有明确正加速）**：
  1. 将 S1.3 实测的 `a800_e2e_scaling_efficiency.json` 通过 `--scaling-json` 传入 `bench.baselines.runner`。
  2. 升级 `bench/baselines/tetriserve.py`：在 `assigned_ranks` 长度 `> 1` 时，协调这组 `parallel_ranks` 通过独立 `torch.distributed` NCCL 子通信组协同执行一次 `RUN_DIT_SP`（对已建立 `home_gpu` 的多轮会话先同步 KV/latent 再做 Ulysses SP 联合去噪，并保持步边界 `on_step_boundary` 抢占 AR），确保上游 `DynStepScheduler` 规划出的多卡 SP 真实落地执行。
- **分支 B（若实测上游 `BagelPipeline` 在 `ulysses_degree > 1` 下不支持多轮 KV 编辑报错，或因 3-way CFG / 通信开销无净加速）**：
  1. 将 S1.3 实测原始 JSON 与报错/耗时对比作为正式证据落盘到 `results_a800/motivation/nvlink_ulysses_sp/`。
  2. 保持 `bench/baselines/tetriserve.py` 单卡 `SP=1` 执行器不变，仅将 `a800_e2e_scaling_efficiency.json` 中的 `SP=1` 耗时更新为 A800 实测值（替代 `DEFAULT_A100_BAGEL_SCALING` 的 `4.9683s / 19.4241s`），实现完全诚实且公平的 A800 TetriServe 对比。

---

### 5.6 【P0/P1】新增统一标定与 Motivation 探针脚本

基于当前 `crossfade` RIFT 架构（零旧 `morphserve` 依赖），在 `scripts/` 下规划 3 个轻量工具脚本：

1. **扩展 `scripts/calibrate_hw.py`（增加 `--probe` 在线模式）**：
   - `--topo-only`：读取 `nvidia-smi topo -m` 与 `/sys/bus/pci/devices/*/numa_node` 自动解析每张卡的 `numa_node` 与 PCIe Root 分组；调用 `_vmm.PeerTransport`（NCCL）实测 `8×8` P2P 带宽矩阵 + 1/2/4-pair NVLink 聚合带宽；实测 1/2/4/8 卡并发 pinned H2D 带宽 → 直接生成 `hw_topology_a800.json`（不再写死 `TopologySpec.a100_default()`）。
   - `--full`：进一步在单卡加载 `BAGEL-7B-MoT` 与 `InternVL-U` 跑空载 warmup + 多次中位数采样，直接生成 `hw_op_profile_a800.json` 及 `runtime-facts.json`（无需先手工跑旧版 `module1/module4` 脚本）。
2. **新增 `scripts/probe_motivation_a800.py`（子命令驱动，对应 S1.3–S1.8）**：
   - `subcommand: ulysses-sp`（移植自历史 `probe_bagel_sp_pcie.py`，改为引用 `bench.baselines.*`，支持 `SP ∈ {1, 2, 4, 8}`）
   - `subcommand: crossover`（NVLink 多流并发 State-Ship vs 28 层 H2D Morph 交叉点）
   - `subcommand: concurrency-wall`（80 GB `C=1..32 × b∈{1,2,4}` CoW vs No-CoW）
   - `subcommand: temporal-chasm`（DiT step/layer CV、4-arm 抢占、CUDA Graph、Green Context 切分、`B=1..8` 合并微批）
   - `subcommand: vmm-sweep`（调用 `_vmm.TriPoolVMM` 跑 `2..256 MiB` 句柄粒度与 500-cycle churn）
   - `subcommand: vllm-twostage`（剖析 80 GB 上 `vllm_omni_twostage` 显存与 SHM 延迟）
3. **新增 `scripts/verify_results_isolation.py`**：
   - 一键校验：① `results/BASELINE_LOCK.sha256.json` 全部哈希 100% 未变更；② `results_a800/` 内无非法 `.log`/`.sqlite`/`.nsys-rep` 且每个子目录五件套 `provenance/` 齐备；③ 支持 `--update-a800-lock` 生成/更新 `results_a800/A800_LOCK.sha256.json`。

---

### 5.7 回归验证门禁（源码改完后的验收标准）

1. **C++ 单测扩展（`tests/cpp/test_control.cc`, `tests/cpp/test_vmm.cc`）**：
   - 新增 `ClusterTopology::A800Sxm48GpuDefault()` / `FromCustomLayout()` 测试：验证 `flat_intra_node_p2p=true` 下节点内任意两卡均归入扁平 NVSwitch 域、4-NUMA 映射正确、H2D 域与 P2P 域独立计数，且 `A100Pcie8GpuDefault()` 行为 100% 不变。
   - 新增 `H2dLock` 跨进程 `max_concurrent_per_half = 2` 测试：验证 2 个进程可并发持锁、第 3 个进程阻塞。
2. **Python 单测扩展（`tests/test_bench.py`, `tests/test_baselines.py`, `tests/test_orchestrator_and_fleet.py`）**：
   - 验证 `--topology-json`、`--op-profile-json` 正确穿透到 `CrossfadeOrchestrator`、`PreemptConfig.ttft_slo_ms` 与隔离 baselines。
   - 验证 AST 隔离测试（`bench/baselines/` 严禁导入 Crossfade 引擎模块、`runtime/vllm_bridge.py` 单文件隔离）依旧全过。
   - 验证 A800 路径防误写守卫：模拟 A800 环境下 `--out-dir results/...` 必须抛错。
3. **全量门禁**：`bash scripts/test.sh` 全绿。

---

## 6. 端到端落地 Checklist

- [ ] **Step 1 宿主机体检**：在 8×A800 跑 §1.1，确认驱动版本、`NV12` 全互联、`nvidia-fabricmanager` 运行中、NUMA 域数量及 `/dev/shm >= 64 GiB`。
- [ ] **Step 2 源码适配与单测**：在 `feat/a800-sxm4-nvlink` 分支完成 §5.1–§5.4 & §5.6（P0/P1 项），本地 + 容器内通过 `bash scripts/test.sh`。
- [ ] **Step 3 构建/迁移镜像**：按 §1.2 构建 `Dockerfile.a800`（或 §1.4 导入旧镜像并增量编 `_control`/`_vmm`/`kvcached._C`），按 §1.5 参数启动容器并通过 §1.6 全部验收门禁。
- [ ] **Step 4 拉取并校验资产**：拉取/迁移 Layer 1（`BAGEL-7B-MoT@5019f57d`、`InternVL-U@f012d760`、`internvlu_pkg`、`Interleaved-Bench v2` suite/images/traces），通过 `scripts/fetch_hf.py --verify-offline`。
- [ ] **Step 5 Wave 0 & Wave 1（标定 + Motivation + 闸门 1 & 2）**：跑 `S1.1–S1.8`，校验 **闸门 1（NVLink P2P `>= 120 GB/s`）**，锁定 `results_a800/calibration/` 三件套（`hw_topology_a800.json`、`hw_op_profile_a800.json`、`a800_e2e_scaling_efficiency.json`），依据 `S1.3` 过 **闸门 2**（决定 §5.5 TetriServe SP 分支），并从 `S1.5` 读取纯 80 GB 临界并发 `C*`。
- [ ] **Step 6 Wave 2a & Wave 2b（P0 主结果 + 控制变量 + 闸门 3）**：先对 S2.2 做 **闸门 3** 单点撞墙预检（确认基线自然触顶 80 GB 显存墙），随后在统一串行 batch runner（含 run 间 8 卡进程清零 & `free_mem > 98%` 检查、`--skip-existing`）下跑完 Wave 2a（`S2.1, S2.2, S2.3, S2.4, S2.9, S2.8`，~15–17 h）与 Wave 2b（`S3.1, S3.2, S3.3`，~6–7 h）。
- [ ] **Step 7 Wave 3（P1 补全）与隔离封版**：跑完 Wave 3（`S2.5, S2.6, S2.7, S3.4`，~9–10 h）；运行 `python3 scripts/verify_results_isolation.py --update-a800-lock`，确认 `results/`（A100）零改动，生成 `results_a800/README.md` 与 `A800_LOCK.sha256.json`。
