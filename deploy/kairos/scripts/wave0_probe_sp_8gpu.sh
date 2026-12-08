#!/usr/bin/env bash
# Wave-0 1x8 GPU empirical probe:
# 1. Probe upstream vllm-omni 0.30.0 BAGEL Ulysses SP in {1, 2, 4} on PCIe A100 for TetriServe (skip with SKIP_SP_PROBE=1).
# 2. Smoke-test Static-Fission+Swap (4U:4G genuine Und weight unloading + NCCL KV shipping).
# 3. Smoke-test official vLLM-Omni 2-stage (`bagel.yaml` SharedMemoryConnector on 2 GPUs).
set -euo pipefail

export KAIROS_PROJECT="${KAIROS_PROJECT:-MORPHSERVE}"
export KAIROS_RUN_ID="${KAIROS_RUN_ID:?set KAIROS_RUN_ID}"
export KAIROS_BUILD="${KAIROS_BUILD:?set KAIROS_BUILD}"
export KAIROS_REQUIRE_BUILD=1
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/stage_install.sh\"}"

source /shared/data/MORPHSERVE/scripts/kairos_common.sh

export CROSSFADE_BUILD_DIR="${BUILD}/build"
export PYTHONPATH="${BUILD}/python:${BUILD}:${BUILD}/third_party/kvcached:${BUILD}/third_party/tetriserve:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODEL_DIR="${MODEL_DIR:-/shared/data/MORPHSERVE/models/BAGEL-7B-MoT}"
mkdir -p "${RUN_DIR}/sp_probe" "${RUN_DIR}/static_fission_smoke" "${RUN_DIR}/vllm_twostage_smoke"

if [ "${SKIP_SP_PROBE:-0}" != "1" ]; then
  echo "== [1/3] Probing upstream BAGEL Ulysses SP in {1, 2, 4} on PCIe A100 =="
  python3 "${BUILD}/baselines/tetriserve/probe_bagel_sp_pcie.py" \
    --model-dir "${MODEL_DIR}" \
    --out-dir "${RUN_DIR}/sp_probe" \
    --sp-degrees "1,2,4" \
    --resolutions "512,1024" \
    --steps 20
else
  echo "== [1/3] Skipped SP probe (SKIP_SP_PROBE=1) =="
fi

if [ "${SKIP_SF_SMOKE:-0}" != "1" ]; then
echo "== [2/3] Smoke-testing isolated Static-Fission+Swap (4U:4G weight drop + NCCL KV ship) =="
cat <<'PY' > /tmp/w0_sf_smoke.py
import json
from pathlib import Path
import sys
from baselines.common.cluster_harness import BaselineRunConfig
from baselines.common.runner import run_isolated_baseline
from crossfade.protocol import SessionSpec, TurnSpec
from eval.workloads import WorkloadSuite


def main() -> int:
    model_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    sessions = [
        SessionSpec(
            f"sf_w0_{i}",
            "interleaved_co_creation",
            "wave0_sf",
            round(i * 0.25, 2),
            (
                TurnSpec(0, "cot_then_dit", "Plan a minimalist alpine cabin scene.", max_ar_tokens=20, height=512, width=512, dit_steps=10),
                TurnSpec(1, "ar_only", "Briefly describe the scene lighting.", max_ar_tokens=16, use_prev_image=True),
            ),
        )
        for i in range(4)
    ]
    suite = WorkloadSuite("wave0_sf_4u4g", "wave0", 0.5, sessions, warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=1.0)
    cfg = BaselineRunConfig(
        policy_name="static_fission_kvswap",
        model_family="bagel",
        num_gpus=8,
        gpus_per_node=8,
        model_dir=str(model_dir),
        bench_root=str(out_dir),
        think_range_s=(0.5, 0.5),
    )
    rep = run_isolated_baseline(cfg, suite, in_memory=False)
    rep.save_json(out_dir / "static_fission_kvswap_smoke.json")
    print("STATIC-FISSION SMOKE:", json.dumps({
        "oom": rep.oom_sessions,
        "err": rep.error_sessions,
        "completed": rep.completed_sessions,
        "sample_errors": rep.meta.get("sample_errors", []),
        "nccl_ships": rep.meta.get("state_ships_total"),
        "nccl_ship_mib": rep.meta.get("state_ship_mib_total"),
        "und_dropped_gib": [round(float(w.get("freed_dormant_mib", 0.0)) / 1024.0, 2) for w in rep.meta.get("worker_stats", []) if w.get("role") == "und"],
        "und_peak_nvml_mib": [w.get("peak_nvml_mib") for w in rep.meta.get("worker_stats", []) if w.get("role") == "und"],
        "gen_peak_nvml_mib": [w.get("peak_nvml_mib") for w in rep.meta.get("worker_stats", []) if w.get("role") == "gen"],
    }), flush=True)
    assert rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == len(suite.sessions), "static_fission_kvswap smoke failed"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
python3 /tmp/w0_sf_smoke.py "${MODEL_DIR}" "${RUN_DIR}/static_fission_smoke"
else
  echo "== [2/3] Skipped Static-Fission smoke (SKIP_SF_SMOKE=1) =="
fi

echo "== [3/3] Smoke-testing official vLLM-Omni 2-stage (bagel.yaml SharedMemoryConnector on 2 GPUs) =="
cat <<'PY' > /tmp/w0_vts_smoke.py
import json
from pathlib import Path
import sys
from baselines.common.cluster_harness import BaselineRunConfig
from baselines.common.runner import run_isolated_baseline
from crossfade.protocol import SessionSpec, TurnSpec
from eval.workloads import WorkloadSuite


def main() -> int:
    model_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    sessions = [
        SessionSpec(
            "vts_w0_0",
            "interleaved_co_creation",
            "wave0_vts",
            0.0,
            (
                TurnSpec(0, "dit_t2i", "A serene wooden cabin beside an alpine lake at sunrise.", height=512, width=512, dit_steps=10),
                TurnSpec(1, "dit_edit", "Add a small red canoe floating near the wooden dock.", height=512, width=512, dit_steps=10, use_prev_image=True),
            ),
        )
    ]
    suite = WorkloadSuite("wave0_vllm_twostage", "wave0", 0.5, sessions, warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=1.0)
    cfg = BaselineRunConfig(
        policy_name="vllm_omni_twostage",
        model_family="bagel",
        num_gpus=2,
        gpus_per_node=2,
        model_dir=str(model_dir),
        bench_root=str(out_dir),
        think_range_s=(0.5, 0.5),
        extra={"vllm_log_dir": str(out_dir / "vllm_logs")},
    )
    rep = run_isolated_baseline(cfg, suite, in_memory=False)
    rep.save_json(out_dir / "vllm_omni_twostage_smoke.json")
    print("VLLM-OMNI TWOSTAGE SMOKE:", json.dumps({
        "oom": rep.oom_sessions,
        "err": rep.error_sessions,
        "completed": rep.completed_sessions,
        "sample_errors": rep.meta.get("sample_errors", []),
        "shm_kv_transfer_stats": rep.meta.get("shm_kv_transfer_stats"),
    }), flush=True)
    assert rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == len(suite.sessions), "vllm_omni_twostage smoke failed"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
CUDA_VISIBLE_DEVICES=0,1 python3 /tmp/w0_vts_smoke.py "${MODEL_DIR}" "${RUN_DIR}/vllm_twostage_smoke"

echo "== PASS: Wave-0 1x8 GPU SP probe & multi-GPU smoke complete =="
