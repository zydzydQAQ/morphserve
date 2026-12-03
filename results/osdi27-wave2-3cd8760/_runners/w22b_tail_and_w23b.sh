#!/usr/bin/env bash
set -euo pipefail
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-805}"
source /shared/data/MORPHSERVE/scripts/morphserve_common.sh
kairos_check_shared_storage

OUT_ROOT="/shared/output/MORPHSERVE/osdi27-wave2-3cd8760"
MODEL="${MODELS}/BAGEL-7B-MoT"
BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
mkdir -p "${OUT_ROOT}/ablations_q110" "${OUT_ROOT}/microbench/module2" "${OUT_ROOT}/seed_variance" "${OUT_ROOT}/think_time"

echo "==== [W2.2-B-TAIL] START no_work_stealing + naive_host_offload @ q=1.10 $(date -Is) ===="
python3 -u "${OUT_ROOT}/_runners/run_w22_ablations.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/ablations_q110" \
  --qps 1.10 \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --include-refs "naive_host_offload" \
  --only-names "no_work_stealing,naive_host_offload" \
  2>&1 | tee -a "${OUT_ROOT}/ablations_q110/run_tail.log"

echo "==== [W2.2-B-TAIL] START twostage_shm @ q=1.10 (expected SIGBUS/OOM ref) $(date -Is) ===="
timeout --kill-after=30 1200 python3 -u "${OUT_ROOT}/_runners/run_w22_ablations.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/ablations_q110" \
  --qps 1.10 \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --include-refs "twostage_shm" \
  --only-names "twostage_shm" \
  2>&1 | tee -a "${OUT_ROOT}/ablations_q110/run_tail.log" || echo "[WARN] twostage_shm exited non-zero (expected /dev/shm SIGBUS)"

echo "==== [W2.2-B-TAIL] RETRY no_queue_sched @ q=1.10 (25m hard cap) $(date -Is) ===="
timeout --kill-after=30 1500 python3 -u "${OUT_ROOT}/_runners/run_w22_ablations.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/ablations_q110" \
  --qps 1.10 \
  --num-gpus 8 \
  --min-steady-sessions 80 \
  --include-refs "" \
  --only-names "no_queue_sched" \
  2>&1 | tee -a "${OUT_ROOT}/ablations_q110/run_tail.log" || echo "[WARN] no_queue_sched timed out or failed at q=1.10; continuing"

kairos_check_shared_storage
echo "==== [W2.2-B-TAIL] START Module-2 8-GPU dualpath microbench $(date -Is) ===="
python3 -u -m morphserve.bench.validate_module2_dualpath \
  --model-dir "${MODEL}" \
  --output-dir "${OUT_ROOT}/microbench/module2" \
  2>&1 | tee "${OUT_ROOT}/microbench/module2/run.log"

kairos_check_shared_storage
echo "==== [W2.3-B] START 3-Seed Variance (seeds=2027,2028; 2026 reused from W2.1 Suite-A) $(date -Is) ===="
python3 -u "${OUT_ROOT}/_runners/run_w23_3seed.py" \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/seed_variance" \
  --num-gpus 8 \
  --qps-points "0.20,0.25" \
  --seeds "2027,2028" \
  --policies "morphserve,prism_tetriserve_coloc" \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/seed_variance/run.log"

kairos_check_shared_storage
echo "==== [W2.3-B] START Think-Time Swap-vs-Recompute Sweep (0,5,15,30s @ q=0.60) $(date -Is) ===="
python3 -u -m morphserve.bench.run_phase2_bagel_main \
  --mode think_time_sweep \
  --model-dir "${MODEL}" \
  --bench-root "${BENCH_DIR}" \
  --output-dir "${OUT_ROOT}/think_time" \
  --num-gpus 8 \
  --think-qps 0.60 \
  --think-times "0.0,5.0,15.0,30.0" \
  --min-steady-sessions 80 \
  2>&1 | tee "${OUT_ROOT}/think_time/run.log"

echo "==== [W2.2B-TAIL + W2.3B] ALL DONE $(date -Is) ===="
