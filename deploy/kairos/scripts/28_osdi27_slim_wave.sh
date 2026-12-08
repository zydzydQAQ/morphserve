#!/usr/bin/env bash
# OSDI '27 Streamlined 8xA100 Wave Runner (reuses immutable KAIROS_BUILD=04ae332 with zero rebuild).
# Supported SLIM_WAVE values:
#   - osdi_w3_slim  (13 runs): 35 GiB rate_scale (paired q=0.20/0.40/1.10 + 4-policy q=0.80) + 3 critical LOO ablations
#   - osdi_w4a_slim (10 runs): 40 GB b=2 VAE at q=0.40 (4 variants) + 3 online slo_scale pairs (default 2.0/3.0 from W1a)
#   - osdi_w4b_slim (10 runs): bursty Gamma CV={2,6} x {Crossfade, Prism-WT, Prism-WT+Queue} + q=0.40 seeds {2027,2028}
set -euo pipefail

export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_REQUIRE_BUILD="${KAIROS_REQUIRE_BUILD:-1}"

: "${SLIM_WAVE:?set SLIM_WAVE (osdi_w3_slim|osdi_w4a_slim|osdi_w4b_slim)}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

kairos_check_shared_storage

MODEL_DIR="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"
OUT_ROOT="${CONSOLIDATION_OUT_ROOT:-${OUTPUT}/osdi27-final-${KAIROS_BUILD}}"
mkdir -p "${OUT_ROOT}/${SLIM_WAVE}"

if [ ! -f "${MODEL_DIR}/MODEL_MANIFEST.json" ] || [ ! -f "${BENCH_DIR}/BENCH_MANIFEST.json" ]; then
  echo "error: missing BAGEL-7B-MoT or Interleaved-Bench manifest" >&2
  exit 1
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${OUT_ROOT}/${SLIM_WAVE}/runtime-facts.json" \
  --model-dir "bagel=${MODEL_DIR}"
cp -f "${BUILD}/BUILD_INFO.json" "${OUT_ROOT}/${SLIM_WAVE}/BUILD_INFO.json"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --memory-summary "${OUT_ROOT}/${SLIM_WAVE}/memory-summary.json" &
SAMPLER_PID=$!

_cleanup() {
  if [ -n "${SAMPLER_PID:-}" ] && kill -0 "$SAMPLER_PID" 2>/dev/null; then
    kill -TERM "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
  fi
  SAMPLER_PID=""
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_m23* /tmp/ms_cons_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

echo "== Pre-warming Python/vLLM-Omni import cache (single process) ..."
python3 -c "import torch, transformers, diffusers, vllm, vllm_omni; from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache" || true

DRIVER_PY="${MORPHSERVE_LOCAL_TMP}/osdi27_slim_driver.py"
cat <<'PY' > "${DRIVER_PY}"
import importlib.util
from pathlib import Path
import sys
import time


def main() -> None:
    slim_wave, model_dir, bench_root, out_root, build_dir = (
        sys.argv[1],
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        Path(sys.argv[4]),
        Path(sys.argv[5]),
    )
    num_gpus = 8

    drv_path = build_dir / "deploy" / "kairos" / "scripts" / "consolidation_batch_driver.py"
    spec = importlib.util.spec_from_file_location("consolidation_batch_driver", drv_path)
    assert spec is not None and spec.loader is not None
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)

    t0 = time.monotonic()
    summary = {
        "schema": "morphserve.osdi27.slim_wave_summary.v1",
        "batch": slim_wave,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": num_gpus,
        "completed_cells": [],
    }

    if slim_wave == "osdi_w3_slim":
        quota_mib = 35.0 * 1024.0
        for q in (0.20, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            pols = drv.CORE_4_POLICIES if abs(q - 0.80) < 1e-6 else drv.PAIRED_2_POLICIES
            for pol in pols:
                tag = f"rate35/{q_tag}/{pol}"
                drv._run_suite_a_cell(
                    tag=tag,
                    policy=pol,
                    qps=q,
                    model_dir=model_dir,
                    bench_root=bench_root,
                    out_dir=out_root / tag,
                    num_gpus=num_gpus,
                    gpu_memory_quota_mib=quota_mib,
                    min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for ab_var in ("uniform_2mib", "no_m1_tripool_vmm", "no_m1_scoped_vae"):
            tag = f"abl35_q080/{ab_var}"
            drv._run_single_ablation_variant(
                variant_name=ab_var,
                model_dir=model_dir,
                bench_root=bench_root,
                out_dir=out_root / tag,
                num_gpus=num_gpus,
                qps=0.80,
                gpu_memory_quota_mib=quota_mib,
            )
            summary["completed_cells"].append(tag)

    elif slim_wave == "osdi_w4a_slim":
        q = 0.40
        q_tag = "q0p40"
        for pol in ("morphserve", "prism_tetriserve_whole_turn", "monolithic_kv_swap"):
            tag = f"b2_vae_40gb/{q_tag}/{pol}"
            drv._run_suite_a_cell(
                tag=tag,
                policy=pol,
                qps=q,
                model_dir=model_dir,
                bench_root=bench_root,
                out_dir=out_root / tag,
                num_gpus=num_gpus,
                min_steady_sessions=80,
                vae_batch_size=2,
            )
            summary["completed_cells"].append(tag)
        tag_nv = f"b2_vae_40gb/{q_tag}/no_m1_tripool_vmm"
        drv._run_single_ablation_variant(
            variant_name="no_m1_tripool_vmm",
            model_dir=model_dir,
            bench_root=bench_root,
            out_dir=out_root / tag_nv,
            num_gpus=num_gpus,
            qps=q,
            vae_batch_size=2,
        )
        summary["completed_cells"].append(tag_nv)
        for k_ar, k_dit in ((1.8, 2.0), (2.5, 3.5), (3.0, 4.0)):
            k_tag = f"kar{k_ar:.1f}_kdit{k_dit:.1f}".replace(".", "p")
            for pol in drv.PAIRED_2_POLICIES:
                tag = f"slo_scale_q040/{k_tag}/{pol}"
                drv._run_suite_a_cell(
                    tag=tag,
                    policy=pol,
                    qps=0.40,
                    model_dir=model_dir,
                    bench_root=bench_root,
                    out_dir=out_root / tag,
                    num_gpus=num_gpus,
                    min_steady_sessions=80,
                    slo_scale_k=k_ar,
                    dit_slo_scale_k=k_dit,
                )
                summary["completed_cells"].append(tag)

    elif slim_wave == "osdi_w4b_slim":
        for cv, min_st in ((2.0, 80), (6.0, 120)):
            cv_tag = f"cv{cv:.1f}".replace(".", "p")
            for pol in ("morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_queue"):
                tag = f"bursty_cv_q025/{cv_tag}/{pol}"
                drv._run_suite_a_cell(
                    tag=tag,
                    policy=pol,
                    qps=0.25,
                    model_dir=model_dir,
                    bench_root=bench_root,
                    out_dir=out_root / tag,
                    num_gpus=num_gpus,
                    min_steady_sessions=min_st,
                    arrival_pattern="gamma",
                    arrival_cv=cv,
                    arrival_seed=2026,
                )
                summary["completed_cells"].append(tag)
        for seed in (2027, 2028):
            for pol in drv.PAIRED_2_POLICIES:
                tag = f"rate40_seeds/s{seed}/q0p40/{pol}"
                drv._run_suite_a_cell(
                    tag=tag,
                    policy=pol,
                    qps=0.40,
                    model_dir=model_dir,
                    bench_root=bench_root,
                    out_dir=out_root / tag,
                    num_gpus=num_gpus,
                    min_steady_sessions=80,
                    arrival_seed=seed,
                )
                summary["completed_cells"].append(tag)

    elif slim_wave == "osdi_w3_4151_laneB":
        # Balanced Lane B (17 runs): 35 GiB slim (13 runs) + native 40 GB b=2 VAE at q=0.40 (4 runs)
        quota_mib = 35.0 * 1024.0
        for q in (0.20, 0.40, 0.80, 1.10):
            q_tag = f"q{q:.2f}".replace(".", "p")
            pols = drv.CORE_4_POLICIES if abs(q - 0.80) < 1e-6 else drv.PAIRED_2_POLICIES
            for pol in pols:
                tag = f"rate35/{q_tag}/{pol}"
                drv._run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=out_root / tag, num_gpus=num_gpus, gpu_memory_quota_mib=quota_mib, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for ab_var in ("uniform_2mib", "no_m1_tripool_vmm", "no_m1_scoped_vae"):
            tag = f"abl35_q080/{ab_var}"
            drv._run_single_ablation_variant(
                variant_name=ab_var, model_dir=model_dir, bench_root=bench_root,
                out_dir=out_root / tag, num_gpus=num_gpus, qps=0.80, gpu_memory_quota_mib=quota_mib,
            )
            summary["completed_cells"].append(tag)
        for pol in ("morphserve", "prism_tetriserve_whole_turn", "monolithic_kv_swap"):
            tag = f"b2_vae_40gb/q0p40/{pol}"
            drv._run_suite_a_cell(
                tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                out_dir=out_root / tag, num_gpus=num_gpus, min_steady_sessions=80, vae_batch_size=2,
            )
            summary["completed_cells"].append(tag)
        tag_nv = "b2_vae_40gb/q0p40/no_m1_tripool_vmm"
        drv._run_single_ablation_variant(
            variant_name="no_m1_tripool_vmm", model_dir=model_dir, bench_root=bench_root,
            out_dir=out_root / tag_nv, num_gpus=num_gpus, qps=0.40, vae_batch_size=2,
        )
        summary["completed_cells"].append(tag_nv)

    elif slim_wave == "osdi_w4_4151_laneA":
        # Balanced Lane A (16 runs, 100% deduplicated against d7c0e5f osdi_ab_hard_points):
        #   - rate40 q=0.25 (x2), q=0.80 (x3) = 5 runs (q=0.15/0.20/0.40/1.10 all covered in ab/lowq!)
        #   - slo_scale (2.5,3.5) & (3.0,4.0) (x2) = 4 runs (1.8/2.0 in ab; 2.0/3.0 is rate40/q0p40 in ab!)
        #   - bursty_cv CV=6.0 (x3) = 3 runs (CV=2.0 & 4.0 in ab)
        #   - rate40_seeds q=0.40 seeds {2027, 2028} (x2) = 4 runs
        tri_pols = ("morphserve", "prism_tetriserve_whole_turn", "prism_tetriserve_wt_queue")
        for q in (0.25, 0.80):
            q_tag = f"q{q:.2f}".replace(".", "p")
            pols = tri_pols if abs(q - 0.80) < 1e-6 else drv.PAIRED_2_POLICIES
            for pol in pols:
                tag = f"rate40/{q_tag}/{pol}"
                drv._run_suite_a_cell(
                    tag=tag, policy=pol, qps=q, model_dir=model_dir, bench_root=bench_root,
                    out_dir=out_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                )
                summary["completed_cells"].append(tag)
        for k_ar, k_dit in ((2.5, 3.5), (3.0, 4.0)):
            k_tag = f"kar{k_ar:.1f}_kdit{k_dit:.1f}".replace(".", "p")
            for pol in drv.PAIRED_2_POLICIES:
                tag = f"slo_scale_q040/{k_tag}/{pol}"
                drv._run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                    out_dir=out_root / tag, num_gpus=num_gpus, min_steady_sessions=80,
                    slo_scale_k=k_ar, dit_slo_scale_k=k_dit,
                )
                summary["completed_cells"].append(tag)
        for pol in tri_pols:
            tag = f"bursty_cv_q025/cv6p0/{pol}"
            drv._run_suite_a_cell(
                tag=tag, policy=pol, qps=0.25, model_dir=model_dir, bench_root=bench_root,
                out_dir=out_root / tag, num_gpus=num_gpus, min_steady_sessions=120,
                arrival_pattern="gamma", arrival_cv=6.0, arrival_seed=2026,
            )
            summary["completed_cells"].append(tag)
        for seed in (2027, 2028):
            for pol in drv.PAIRED_2_POLICIES:
                tag = f"rate40_seeds/s{seed}/q0p40/{pol}"
                drv._run_suite_a_cell(
                    tag=tag, policy=pol, qps=0.40, model_dir=model_dir, bench_root=bench_root,
                    out_dir=out_root / tag, num_gpus=num_gpus, min_steady_sessions=80, arrival_seed=seed,
                )
                summary["completed_cells"].append(tag)
    else:
        raise ValueError(f"Unsupported SLIM_WAVE '{slim_wave}'")

    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    summary["status"] = "ok"
    drv.write_json_report(out_root / f"{slim_wave}_batch_summary.json", summary)
    print(f"== [SLIM WAVE DONE] {slim_wave}: {len(summary['completed_cells'])} cells in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
PY
python3 "${DRIVER_PY}" "${SLIM_WAVE}" "${MODEL_DIR}" "${BENCH_DIR}" "${OUT_ROOT}" "${BUILD}"

kairos_check_shared_storage
echo "== Slim 8-GPU wave ${SLIM_WAVE} completed cleanly: ${OUT_ROOT}"
