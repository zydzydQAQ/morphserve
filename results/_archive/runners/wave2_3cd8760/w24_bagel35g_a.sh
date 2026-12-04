#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760/bagel_35gib"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}"

echo "==== [W2.4-A] START BAGEL 35.0 GiB Quota (5 policies @ q=0.40, 0.80) $(date -Is) ===="
for POL in morphserve prism_tetriserve_coloc graceful_admission_coloc monolithic_dp static_nccl_fission; do
  kairos_check_shared_storage
  P_OUT="${OUT_ROOT}/${POL}"
  mkdir -p "${P_OUT}"
  python3 -u -m morphserve.bench.run_phase2_bagel_main \
    --mode suite_a \
    --model-dir "${MODEL}" \
    --bench-root "${BENCH_DIR}" \
    --output-dir "${P_OUT}" \
    --num-gpus 8 \
    --qps-points "0.40,0.80" \
    --min-steady-sessions 80 \
    --gpu-memory-quota-mib 35840 \
    --policies "${POL}" \
    --skip-ablations \
    2>&1 | tee "${P_OUT}/run.log"
done

echo "==== [W2.4-A] START BAGEL 35.0 GiB Quota Ablations (-M1 VMM, -M1 VAE) $(date -Is) ===="
for Q in 0.40 0.80; do
  kairos_check_shared_storage
  QTAG="${Q/./p}"
  python3 -u /shared/output/MORPHSERVE/osdi27-wave2-3cd8760/_runners/run_w22_ablations.py \
    --model-dir "${MODEL}" \
    --bench-root "${BENCH_DIR}" \
    --output-dir "${OUT_ROOT}/ab_q${QTAG}" \
    --qps "${Q}" \
    --num-gpus 8 \
    --min-steady-sessions 80 \
    --gpu-memory-quota-mib 35840 \
    --include-refs "" \
    --only-names "no_m1_tripool_vmm,no_m1_scoped_vae" \
    2>&1 | tee "${OUT_ROOT}/ab_q${QTAG}_run.log"
done
echo "==== [W2.4-A] ALL DONE $(date -Is) ===="
