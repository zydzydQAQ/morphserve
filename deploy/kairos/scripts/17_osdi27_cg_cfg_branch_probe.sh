#!/usr/bin/env bash
# OSDI '27 C1 Closure Probe (1x1 A100-40GB):
#   Per-CFG-Branch (~13.5 ms) & Attn/MLP Sub-Layer (~8.9 ms) Preemption under CUDA Graph AR Decode
#   (14.31 ms/tok B=1, coalesced 14.39 ms/tok B=2) across 512x512 & 1024x1024 BAGEL-7B-MoT.
#
# Measures:
#   1. Isolated per-branch-layer & Attn/MLP sub-layer CUDA-event latency (mean/P50/P95/CV)
#      vs stock 3-way batched CFG (~41.0 ms @ 1024^2), plus unbatching DiT step overhead (%).
#   2. Live 1-AR and 2-AR (anti-phase) mid-DiT preemption under CUDA Graph AR comparing:
#        - Step-level preemption (`step_level_1tok`, `step_level_wt`)
#        - Per-layer 3-way grouped preemption (`per_layer_grouped_d50ms`, `per_layer_grouped_2x_cg`)
#        - Per-CFG-branch preemption (`cfg_branch_d50ms`, `cfg_branch_2x_cg`) with coalesced B=2 CG AR
#        - Per-CFG-branch Attn/MLP sub-layer preemption (`cfg_branch_sublayer_2x_cg`)
#   3. TTFT P95, TPOT P50/P95/P99, TPOT SLO attainment at BOTH 2x CG (~28.62 ms) and 50 ms SLA,
#      and B=1 image bit-exactness (latent + FLUX VAE RGB SHA256 / max_abs_diff / SSIM = 1.0000).
#
# Usage (submit as a 1x1 GPU Kairos job with KAIROS_BUILD=<sha> and MOUNT_SHARED=true):
#   bash /shared/data/MORPHSERVE/scripts/17_osdi27_cg_cfg_branch_probe.sh
set -euo pipefail

export KAIROS_RUN_ID="${KAIROS_RUN_ID:-osdi27_cg_cfg_branch_$(date -u +%Y%m%d_%H%M%S)}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/scripts/build_stage.sh\"}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

# Keep all ephemeral caches strictly on container-local /tmp to protect /shared (/data).
export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
export PIP_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/cache/pip"
export LD_LIBRARY_PATH="${BUILD}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "${TMPDIR}" "${PIP_CACHE_DIR}"

_enforce_shared_storage_stopline() {
  local shared_root="${KAIROS_SHARED_ROOT:-/shared}"
  local max_gib="${KAIROS_MAX_USED_GIB:-850}"
  local max_pct="${KAIROS_MAX_PERCENT:-85}"
  local df_line used_gib used_pct
  df_line=$(df -P -BG "${shared_root}" | awk 'NR==2 {print $3, $5}')
  used_gib=$(echo "${df_line}" | awk '{gsub(/[^0-9]/, "", $1); print $1}')
  used_pct=$(echo "${df_line}" | awk '{gsub(/[^0-9]/, "", $2); print $2}')
  if [ -z "${used_gib}" ] || [ -z "${used_pct}" ]; then
    echo "error: failed to parse df -P -BG output for ${shared_root}: ${df_line}" >&2
    exit 1
  fi
  if [ "${used_gib}" -gt "${max_gib}" ] || [ "${used_pct}" -ge "${max_pct}" ]; then
    echo "error: ${shared_root} stop-line breached (used=${used_gib}G > ${max_gib}G or pct=${used_pct}% >= ${max_pct}%); stopping" >&2
    exit 1
  fi
  kairos_check_shared_storage
}

_enforce_shared_storage_stopline

BAGEL_DIR="${MORPHSERVE_BAGEL_MODEL_DIR:-${MODELS}/BAGEL-7B-MoT}"
BATCH_SIZES="${MORPHSERVE_BATCH_SIZES:-1,2,4,8}"
CTX_LEN="${MORPHSERVE_CTX_LEN:-1024}"
RESOLUTIONS="${MORPHSERVE_RESOLUTIONS:-512,1024}"
INTERACTIVE_SLA_MS="${MORPHSERVE_INTERACTIVE_SLA_MS:-50.0}"
GUARD_MS="${MORPHSERVE_GUARD_MS:-2.0}"
CFG_STEPS_512="${MORPHSERVE_CFG_BRANCH_DIT_STEPS_512:-4}"
CFG_STEPS_1024="${MORPHSERVE_CFG_BRANCH_DIT_STEPS_1024:-3}"
CFG_TOKS_512="${MORPHSERVE_CFG_BRANCH_AR_TOKENS_512:-16}"
CFG_TOKS_1024="${MORPHSERVE_CFG_BRANCH_AR_TOKENS_1024:-24}"
CFG_BRANCH_ONLY="${MORPHSERVE_CFG_BRANCH_ONLY:-0}"
SKIP_BATCH_INVARIANT="${MORPHSERVE_SKIP_BATCH_INVARIANT:-1}"

if [ ! -f "${BAGEL_DIR}/MODEL_MANIFEST.json" ]; then
  echo "error: verified BAGEL-7B-MoT not found at ${BAGEL_DIR}" >&2
  exit 1
fi

if [ -f "${BUILD}/BUILD_INFO.json" ] && [ ! -f "${RUN_DIR}/BUILD_INFO.json" ]; then
  cp "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/BUILD_INFO.json"
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}"

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --memory-summary "${RUN_DIR}/memory-summary.json" &
SAMPLER_PID=$!

_cleanup() {
  if [ -n "${SAMPLER_PID:-}" ] && kill -0 "${SAMPLER_PID}" 2>/dev/null; then
    kill -TERM "${SAMPLER_PID}" 2>/dev/null || true
    wait "${SAMPLER_PID}" 2>/dev/null || true
  fi
  SAMPLER_PID=""
  rm -rf "${MORPHSERVE_LOCAL_TMP}" /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

OUT_JSON="${RUN_DIR}/osdi27_cg_cfg_branch_preempt.json"

echo "== [OSDI '27 C1 CG+CFG-Branch 1x1 GPU] model=${BAGEL_DIR} res=${RESOLUTIONS} ctx=${CTX_LEN} guard=${GUARD_MS}ms only=${CFG_BRANCH_ONLY}"

# 1. Fast (<1s) offline synthetic sanity gate before loading 27.5 GiB weights.
python3 -m morphserve.bench.probe_m4_cudagraph_sensitivity \
  --synthetic \
  --enable-cfg-branch-preempt \
  --resolutions "${RESOLUTIONS}" \
  --output-json "${MORPHSERVE_LOCAL_TMP}/dry_cg_cfg_branch.json" >/dev/null

# 2. Live 1xA100 CUDA Graph AR + Per-CFG-Branch / Sub-Layer Preemption Probe.
EXTRA_FLAGS=()
if [ "${CFG_BRANCH_ONLY}" = "1" ]; then
  EXTRA_FLAGS+=(--cfg-branch-only)
fi
if [ "${SKIP_BATCH_INVARIANT}" = "1" ]; then
  EXTRA_FLAGS+=(--skip-batch-invariant)
fi

python3 -m morphserve.bench.probe_m4_cudagraph_sensitivity \
  --model-dir "${BAGEL_DIR}" \
  --batch-sizes "${BATCH_SIZES}" \
  --ctx-len "${CTX_LEN}" \
  --resolutions "${RESOLUTIONS}" \
  --interactive-sla-ms "${INTERACTIVE_SLA_MS}" \
  --guard-ms "${GUARD_MS}" \
  --enable-cfg-branch-preempt \
  --cfg-branch-dit-steps-512 "${CFG_STEPS_512}" \
  --cfg-branch-dit-steps-1024 "${CFG_STEPS_1024}" \
  --cfg-branch-ar-tokens-512 "${CFG_TOKS_512}" \
  --cfg-branch-ar-tokens-1024 "${CFG_TOKS_1024}" \
  "${EXTRA_FLAGS[@]}" \
  --output-json "${OUT_JSON}" >/dev/null

# 3. Print compact human-readable summary table to job stdout.
python3 - "${OUT_JSON}" <<'PY'
import json, sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ca = rep.get("check_a_ar_decode_cudagraph_vs_eager", {})
print(
    f"== SUMMARY: status={rep.get('status')} gpu={rep.get('gpu_name')} "
    f"T0_cg_B1={ca.get('t0_cudagraph_b1_ms')}ms T0_cg_B2={ca.get('t0_cudagraph_b2_ms')}ms "
    f"peak_vram={rep.get('peak_vram_allocated_gib')}GiB elapsed={rep.get('elapsed_s')}s"
)
cd = rep.get("check_d_cfg_branch_preemption", {})
for res_k, r in cd.items():
    if r.get("status") != "ok":
        print(f"  [{res_k}] ERROR: {r.get('error')}")
        continue
    iq = r["isolated_quantum_profile"]
    st = iq["stock_3way_grouped_layer"]
    br = iq["cfg_branch_layer"]
    sl = iq["cfg_branch_sublayer"]
    print(
        f"  [{res_k}] Quantum P50/P95/CV: grouped={st['p50_ms']}/{st['p95_ms']}ms ({st['cv_pct']}%) | "
        f"cfg_branch={br['p50_ms']}/{br['p95_ms']}ms ({br['cv_pct']}%, oh={br['unbatching_overhead_pct']}%) | "
        f"sublayer attn={sl['attn']['p50_ms']}ms mlp={sl['mlp']['p50_ms']}ms (oh={sl['overhead_vs_stock_pct']}%)"
    )
    for skey in ("live_preemption_1ar", "live_preemption_2ar_antiphase"):
        print(f"    -- {skey} --")
        for pname, row in r.get(skey, {}).items():
            print(
                f"      {pname:26s} TTFT_p95={row['ttft_p95_ms']:7.2f}ms "
                f"TPOT_p50/p95/p99={row['tpot_p50_ms']:6.2f}/{row['tpot_p95_ms']:6.2f}/{row['tpot_p99_ms']:6.2f}ms "
                f"SLO(2xCG)={row['slo_attainment_2x_cg_pct']:5.1f}% SLO(50ms)={row['slo_attainment_50ms_pct']:5.1f}% "
                f"coal={row['coalesce_rate_pct']:5.1f}% exact={row['dit_latent_bit_exact_vs_own_solo']}"
            )
    ex = r.get("b1_image_exactness", {})
    for ek in (
        "cfg_branch_preempt_vs_cfg_branch_solo",
        "cfg_branch_sublayer_preempt_vs_cfg_branch_solo",
        "cfg_branch_solo_vs_stock_3way_cfg",
    ):
        if ek in ex:
            m = ex[ek]
            print(
                f"    exactness[{ek}]: lat_exact={m.get('latent_bit_exact')} "
                f"lat_max_diff={m.get('latent_max_abs_diff')} "
                f"img_sha_match={m.get('image_sha256_match')} "
                f"rgb_max_u8={m.get('rgb_max_abs_diff_u8')} ssim={m.get('ssim')}"
            )
PY

_enforce_shared_storage_stopline
echo "== OSDI '27 CG+CFG-Branch Preemption Probe completed cleanly: ${OUT_JSON}"
