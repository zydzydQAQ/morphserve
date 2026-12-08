#!/usr/bin/env bash
# OSDI '27 Fine-Grained Multi-Turn Input-Sensitivity & Component Breakdown Profiler (1x1 A100-40GB)
#
# Reuses existing verified KAIROS_BUILD (default e128a7d) + tiny standalone probe script
# under /shared/data/MORPHSERVE/scripts/mot_multiturn_profile/ to avoid duplicate builds.
set -euo pipefail

export KAIROS_RUN_ID="${KAIROS_RUN_ID:-ms-mot-mt-prof-1g-r1}"
export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-85}"
export KAIROS_MAX_USED_GIB="${KAIROS_MAX_USED_GIB:-850}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

export TMPDIR="${MORPHSERVE_LOCAL_TMP}/tmp"
export PIP_CACHE_DIR="${MORPHSERVE_LOCAL_TMP}/cache/pip"
export PYTHONDONTWRITEBYTECODE=1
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

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
IVLU_DIR="${MODELS}/InternVL-U"
VENDOR_DIR="${DATA}/vendor/internvlu_pkg"
if [ -d "${DATA}/benchmarks/interleaved-bench-v2" ]; then
  BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v2"
else
  BENCH_DIR="${DATA}/benchmarks/interleaved-bench-v1"
fi
PROBE_DIR="${MORPHSERVE_PROBE_DIR:-/shared/data/MORPHSERVE/scripts/mot_multiturn_profile}"
OUT_JSON="${RUN_DIR}/mot-multiturn-breakdown.json"

if [ -f "${BUILD}/BUILD_INFO.json" ] && [ ! -f "${RUN_DIR}/BUILD_INFO.json" ]; then
  cp "${BUILD}/BUILD_INFO.json" "${RUN_DIR}/BUILD_INFO.json"
fi

python3 /shared/data/MORPHSERVE/scripts/kairos_runtime_audit.py \
  --output "${RUN_DIR}/runtime-facts.json" \
  --model-dir "bagel=${BAGEL_DIR}" \
  --model-dir "internvlu=${IVLU_DIR}"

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

# 1. Fast (<1s) offline dry-run gate before loading weights
python3 "${PROBE_DIR}/probe_mot_multiturn_breakdown.py" \
  --dry-run \
  --output-json "${MORPHSERVE_LOCAL_TMP}/dry_breakdown.json"

# 2. Live 1xA100 Fine-Grained Multi-Turn Breakdown Profiler
EXTRA_ARGS=()
if [ -d "${IVLU_DIR}" ] && [ "${SKIP_IVLU:-0}" != "1" ]; then
  EXTRA_ARGS+=(--ivlu-dir "${IVLU_DIR}" --vendor-dir "${VENDOR_DIR}" --bench-root "${BENCH_DIR}")
fi

python3 "${PROBE_DIR}/probe_mot_multiturn_breakdown.py" \
  --bagel-dir "${BAGEL_DIR}" \
  --dit-steps "${MORPHSERVE_DIT_STEPS:-20}" \
  --ivlu-steps "${MORPHSERVE_IVLU_STEPS:-16}" \
  "${EXTRA_ARGS[@]}" \
  --output-json "${OUT_JSON}"

# 3. Print compact human-readable breakdown summary to stdout
python3 - "${OUT_JSON}" <<'PY'
import json, sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"== MULTITURN BREAKDOWN SUMMARY: status={rep.get('status')} gpu={rep.get('device_name')} elapsed={rep.get('elapsed_seconds')}s")
bg = rep.get("bagel", {})
s1 = bg.get("sweep1_chained_edit_turns_x_res", {})
for res_k, blk in s1.items():
    print(f"  [Sweep1 Chained Edit {res_k}] status={blk.get('status')}")
    for t in blk.get("turns", []):
        bd = t["breakdown"]
        p = bd["pct"]
        print(
            f"    T{t['turn']} (seq={t['main_seq_len']:5d}, KV={t['kv_main_mib']:6.1f}MiB): tot={bd['total_ms']:7.1f}ms | "
            f"dit_attn={p.get('dit_attn_ms',0):4.1f}% dit_mlp={p.get('dit_mlp_ms',0):4.1f}% dit_oth={p.get('dit_other_ms',0):4.1f}% "
            f"vae_dec={p.get('vae_decode_ms',0):4.1f}% | vae_enc={p.get('vae_encode_ms',0):3.1f}% vae_pf={p.get('vae_kv_prefill_ms',0):4.1f}% "
            f"vit_enc={p.get('vit_encode_ms',0):4.1f}% vit_pf={p.get('vit_kv_prefill_ms',0):4.1f}% txt={p.get('text_prefill_ms',0):3.1f}%"
        )
s3 = bg.get("sweep3_vqa_image_count", [])
print("  [Sweep3 VQA Image Count]")
for r in s3:
    if "breakdown" in r:
        bd = r["breakdown"]
        print(
            f"    {r['case']:16s}: seq={r['seq_len_after']:5d} TTFT={r['ttft_ms']:6.1f}ms tot={bd['total_ms']:6.1f}ms | "
            f"prep={bd['pct'].get('img_prep_ms',0):4.1f}% vit_enc={bd['pct'].get('vit_encode_ms',0):4.1f}% "
            f"vit_pf={bd['pct'].get('vit_kv_prefill_ms',0):4.1f}% txt={bd['pct'].get('text_prefill_ms',0):4.1f}% "
            f"ar_attn={bd['pct'].get('ar_attn_ms',0):4.1f}% ar_mlp={bd['pct'].get('ar_mlp_ms',0):4.1f}%"
        )
s4 = bg.get("sweep4_text_input_length", {})
for mk in ("ar_0img", "ar_1img_512", "dit_t2i_512"):
    print(f"  [Sweep4 Text Length: {mk}]")
    for r in s4.get(mk, []):
        if "breakdown" in r:
            bd = r["breakdown"]
            p = bd["pct"]
            print(
                f"    tok={r['actual_text_tokens']:4d} (seq={r['seq_len_after']:5d}): tot={bd['total_ms']:6.1f}ms | "
                f"txt_pf={bd['ms'].get('text_kv_prefill_ms',0):5.1f}ms ({p.get('text_kv_prefill_ms',0):4.1f}%) "
                f"vit={bd['ms'].get('vit_encode_ms',0)+bd['ms'].get('vit_kv_prefill_ms',0):5.1f}ms"
            )
iv = rep.get("internvl_u", {})
if iv:
    print(f"  [Sweep6 InternVL-U] status={iv.get('status')}")
    for res_k, blk in iv.get("chained_edit", {}).items():
        for t in blk.get("turns", []):
            bd = t["breakdown"]
            p = bd["pct"]
            print(
                f"    IVLU {res_k} T{t['turn']} (bridge={t['bridge_mib']}MiB): tot={bd['total_ms']:6.1f}ms | "
                f"proc={p['processor_ms']:4.1f}% vlm_br={p['vlm_bridge_ms']:4.1f}% br_prep={p['bridge_prep_ms']:4.1f}% "
                f"dit={p['dit_denoise_ms']:4.1f}% vae={p['vae_decode_ms']:4.1f}%"
            )
PY

_enforce_shared_storage_stopline
echo "== Multi-turn breakdown profiling completed cleanly: ${OUT_JSON}"
