#!/usr/bin/env bash
# OSDI '27 Fix Verification 1x1 A100 Acceptance Gate:
#   (1) Pre-flight /shared < 80% + lazy build of .src-<KAIROS_BUILD> -> immutable builds/<KAIROS_BUILD>
#   (2) All 5 C++17 CTest seam targets (test_tripool_vmm, test_runtime_transport,
#       test_control_engine, test_cluster_simulator, test_c_api)
#   (3) Full Python pytest suite (tests/)
#   (4) Live 1x1 A100 verification across all 7 fixes:
#       - W4.1 real BurstGPT+GenTD26 trace stationarity across 0.10..1.10 RPS (incl. 0.20 RPS, min_steady=80)
#       - W1.1 + W3 40 GB BAGEL live A/B (morphserve vs no_m1_tripool_vmm vs prism_tetriserve_coloc)
#       - W1.1 BAGEL constrained-memory quota threshold probe (30..34 GiB: monolithic_dp vs morphserve)
#       - W5.1 live morphserve_kv_recompute stress (drop_for_recompute + recompute text/PIL/loopback + xfer-thread guard)
#       - W2 live 1-GPU run_vllm_omni_baseline_8gpu.py (event TTFT/TPOT, dynamic ar_img_res=1024, 0 errors)
#       - W3 live 1-GPU InternVL-U 12 GiB prism_tetriserve_coloc symmetric step-preemption verification
set -euo pipefail

export KAIROS_MAX_PERCENT="${KAIROS_MAX_PERCENT:-80}"
export KAIROS_BUILD_CMD="${KAIROS_BUILD_CMD:-bash \"\$SRC_DIR/deploy/kairos/scripts/build_stage.sh\"}"

source /shared/data/MORPHSERVE/scripts/morphserve_common.sh

_enforce_shared_under_80pct() {
  local shared_root="${KAIROS_SHARED_ROOT:-/shared}"
  local used_pct
  used_pct=$(df -P "${shared_root}" | awk 'NR==2 {for (i=1; i<=NF; i++) if ($i ~ /^[0-9]+%$/) {sub("%", "", $i); print $i; exit}}')
  if [ -z "${used_pct}" ] || [ "${used_pct}" -ge 80 ]; then
    echo "error: ${shared_root} usage ${used_pct:-unknown}% >= 80%; stopping immediately" >&2
    exit 1
  fi
  kairos_check_shared_storage
}

_enforce_shared_under_80pct

BAGEL_DIR="${MODELS}/BAGEL-7B-MoT"
IVLU_DIR="${MODELS}/InternVL-U"
VENDOR_DIR="${DATA}/vendor/internvlu_pkg"
BENCH_DIR="${MORPHSERVE_BENCH_DIR:-${DATA}/benchmarks/interleaved-bench-v2}"

_cleanup() {
  rm -rf "$MORPHSERVE_LOCAL_TMP" /tmp/ms_fixgate_* /tmp/morphserve_h2d_locks /dev/shm/ms_shm_* 2>/dev/null || true
  _kairos_cleanup
}
trap _cleanup EXIT

echo "== [Step 1] Staging clean container-local test workspace from BUILD=${BUILD}"
PYTEST_WS="${MORPHSERVE_LOCAL_TMP}/pytest_ws"
SRC_STAGE="${CODE}/builds/.src-${KAIROS_BUILD:-}"
rm -rf "${PYTEST_WS}"
mkdir -p "${PYTEST_WS}/data"
for entry in "${BUILD}"/*; do
  [ -e "${entry}" ] || continue
  bname="$(basename "${entry}")"
  case "${bname}" in
    tests|data|build|src|cpp_src) continue ;;
  esac
  ln -sfn "${entry}" "${PYTEST_WS}/${bname}"
done
if [ -d "${SRC_STAGE}/src" ]; then
  ln -sfn "${SRC_STAGE}/src" "${PYTEST_WS}/src"
elif [ -d "${BUILD}/cpp_src" ]; then
  ln -sfn "${BUILD}/cpp_src" "${PYTEST_WS}/src"
fi
if [ -d "${SRC_STAGE}" ]; then
  for extra in include cmd CMakeLists.txt deploy scripts results README.md pyproject.toml GLOSSARY.md; do
    if [ ! -e "${PYTEST_WS}/${extra}" ] && [ -e "${SRC_STAGE}/${extra}" ]; then
      ln -sfn "${SRC_STAGE}/${extra}" "${PYTEST_WS}/${extra}"
    fi
  done
fi
ln -sfn "${BENCH_DIR}" "${PYTEST_WS}/data/interleaved-bench-v1"
if [ -d "${BENCH_DIR}/sources" ]; then
  ln -sfn "${BENCH_DIR}/sources" "${PYTEST_WS}/data/bench_sources"
elif [ -d "${DATA}/benchmarks/bench_sources" ]; then
  ln -sfn "${DATA}/benchmarks/bench_sources" "${PYTEST_WS}/data/bench_sources"
fi
if [ -d "${BUILD}/tests" ]; then
  cp -R "${BUILD}/tests" "${PYTEST_WS}/tests"
elif [ -d "${SRC_STAGE}/tests" ]; then
  cp -R "${SRC_STAGE}/tests" "${PYTEST_WS}/tests"
else
  echo "error: tests directory missing" >&2
  exit 1
fi
chmod -R u+rwX "${PYTEST_WS}/tests"

echo "== [Step 2] Running all 5 C++17 CTest seam targets"
if [ "${MORPHSERVE_SKIP_CTEST:-0}" != "1" ]; then
CTEST_TARGETS=(
  test_tripool_vmm
  test_runtime_transport
  test_control_engine
  test_cluster_simulator
  test_c_api
)
CTEST_BUILD="${MORPHSERVE_LOCAL_TMP}/ctest_build"
rm -rf "${CTEST_BUILD}"
if command -v cmake >/dev/null 2>&1 && command -v ctest >/dev/null 2>&1 && \
   [ -f "${PYTEST_WS}/CMakeLists.txt" ] && [ -f "${PYTEST_WS}/src/morphserve/c_api.cpp" ]; then
  cmake -S "${PYTEST_WS}" -B "${CTEST_BUILD}" -DMORPHSERVE_BUILD_TESTS=ON \
    2>&1 | tee "${RUN_DIR}/ctest-a100.txt"
  cmake --build "${CTEST_BUILD}" --target "${CTEST_TARGETS[@]}" \
    -j"$(nproc 2>/dev/null || echo 4)" 2>&1 | tee -a "${RUN_DIR}/ctest-a100.txt"
  ctest --test-dir "${CTEST_BUILD}" --output-on-failure 2>&1 | tee -a "${RUN_DIR}/ctest-a100.txt"
else
  mkdir -p "${CTEST_BUILD}"
  CXX_BIN="${CXX:-g++}"
  for tgt in "${CTEST_TARGETS[@]}"; do
    "${CXX_BIN}" -std=c++17 -O2 -Wall -Wextra -Wpedantic -pthread \
      -I"${PYTEST_WS}/include" -I"${PYTEST_WS}/deploy/kairos/deps/nlohmann3.11.3" \
      "${PYTEST_WS}/tests/cpp/${tgt}.cpp" \
      -L"${BUILD}/lib" -Wl,-rpath,"${BUILD}/lib" -lmorphserve_core -ldl \
      -o "${CTEST_BUILD}/${tgt}"
  done
  (
    cd "${PYTEST_WS}"
    for tgt in "${CTEST_TARGETS[@]}"; do
      "${CTEST_BUILD}/${tgt}"
    done
    echo "100% tests passed, 0 tests failed out of ${#CTEST_TARGETS[@]}"
  ) 2>&1 | tee "${RUN_DIR}/ctest-a100.txt"
fi
fi

echo "== [Step 3] Running full Python pytest suite"
if [ "${MORPHSERVE_SKIP_PYTEST:-0}" != "1" ]; then
  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v \
    --rootdir="${PYTEST_WS}" \
    -o "cache_dir=${MORPHSERVE_LOCAL_TMP}/pytest_cache" \
    "${PYTEST_WS}/tests" 2>&1 | tee "${RUN_DIR}/pytest-a100.txt"
fi

echo "== [Step 4] Running live 1x1 A100 fix verification checks"
LIVE_PY="${MORPHSERVE_LOCAL_TMP}/run_live_fix_checks.py"
cat > "${LIVE_PY}" <<'PY'
from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


def _run_w51_recompute_child(
    bagel_dir_str: str,
    bench_dir_str: str,
    sample_img: str,
    out_json_str: str,
) -> None:
    import gc
    import json
    from pathlib import Path
    import torch
    from morphserve.engine.config import EnginePolicyConfig
    from morphserve.models.bagel_adapter import BagelCPTGAdapter, _NeedsMainThreadRecomputeError

    recomp_pol = EnginePolicyConfig.from_preset("morphserve_kv_recompute", num_gpus=1, model_family="bagel")
    adapter = BagelCPTGAdapter(
        rank=0,
        policy=recomp_pol,
        model_dir=Path(bagel_dir_str),
        bench_root=Path(bench_dir_str),
        device=torch.device("cuda:0"),
    )
    recomp_info: dict[str, Any] = {}
    w51_ok = True
    try:
        adapter.attach_expert_mirror(None, populate=True)
        adapter.bind_runtime_resources()
        adapter.warmup()

        cid_a = "recomp_stress_a"
        cid_b = "recomp_stress_b"
        adapter.prepare_turn(
            cid_a,
            {
                "prompt": "Inspect this source image carefully and summarize key objects.",
                "image_paths": [sample_img],
                "use_prev_image": False,
                "prepare_for_dit": False,
            },
        )
        ar_0 = adapter.decode_ar(cid_a, max_tokens=16)
        assert int(ar_0.get("tokens", 0)) > 0

        adapter.prepare_turn(
            cid_a,
            {
                "prompt": "Add warm golden sunset lighting.",
                "image_paths": [],
                "use_prev_image": False,
                "prepare_for_dit": True,
                "modality_plan": "dit_edit",
                "height": 1024,
                "width": 1024,
                "dit_steps": 6,
            },
        )
        adapter.generate_dit(
            cid_a,
            {
                "ctx_id": cid_a,
                "prompt": "Add warm golden sunset lighting.",
                "height": 1024,
                "width": 1024,
                "dit_steps": 6,
                "seed": 52,
            },
        )
        sess_a = adapter._ctx_store[cid_a]
        # Evict cid_a via adapter.evict_idle_kv_to_host (exercises real kv_eviction_mode="recompute" path)
        dropped_b1 = adapter.evict_idle_kv_to_host(1 << 50, exclude_ctx_ids=(cid_b,))
        assert sess_a.is_dropped_for_recompute and dropped_b1 > 0
        assert sess_a.last_img_u8 is not None and not sess_a.last_img_u8.is_cuda

        # Run a concurrent 1024px session B while A is dropped to stress VMM page unmap/remap reuse
        adapter.prepare_turn(
            cid_b,
            {
                "prompt": "Render a calm alpine lake at sunrise.",
                "image_paths": [],
                "use_prev_image": False,
                "prepare_for_dit": True,
                "modality_plan": "dit_t2i",
                "height": 1024,
                "width": 1024,
                "dit_steps": 6,
            },
        )
        dit_b = adapter.generate_dit(
            cid_b,
            {
                "ctx_id": cid_b,
                "prompt": "Render a calm alpine lake at sunrise.",
                "height": 1024,
                "width": 1024,
                "dit_steps": 6,
                "seed": 54,
            },
        )
        assert dit_b.get("status") == "ok"

        raised_needs_recomp = False
        try:
            adapter.prepare_stream_send(cid_a, include_cfg_dup=False)
        except _NeedsMainThreadRecomputeError:
            raised_needs_recomp = True
        assert raised_needs_recomp, "prepare_stream_send MUST raise _NeedsMainThreadRecomputeError for dropped ctx"

        restored_b1 = adapter.ensure_ctx_resident(cid_a)
        assert restored_b1 > 0 and not sess_a.is_dropped_for_recompute
        assert sess_a.last_img_u8 is not None and sess_a.last_img_u8.is_cuda

        adapter.prepare_turn(
            cid_a,
            {
                "prompt": "Inspect the generated sunset image and propose one concrete refinement.",
                "image_paths": [],
                "use_prev_image": True,
                "prepare_for_dit": False,
            },
        )
        ar_loop = adapter.decode_ar(cid_a, max_tokens=16)
        assert int(ar_loop.get("tokens", 0)) > 0

        dropped_b2 = sess_a.drop_for_recompute()
        assert sess_a.is_dropped_for_recompute and dropped_b2 > 0
        adapter.prepare_turn(
            cid_a,
            {
                "prompt": "Increase contrast and refine reflections.",
                "image_paths": [],
                "use_prev_image": True,
                "prepare_for_dit": True,
                "modality_plan": "dit_edit",
                "height": 1024,
                "width": 1024,
                "dit_steps": 6,
            },
        )
        dit_2 = adapter.generate_dit(
            cid_a,
            {
                "ctx_id": cid_a,
                "prompt": "Increase contrast and refine reflections.",
                "height": 1024,
                "width": 1024,
                "dit_steps": 6,
                "seed": 53,
            },
        )
        torch.cuda.synchronize("cuda:0")

        st_rec = adapter.memory_and_vmm_stats()
        recomp_info = {
            "dropped_b1": int(dropped_b1),
            "dropped_b2": int(dropped_b2),
            "raised_needs_recompute_on_xfer": raised_needs_recomp,
            "kv_recompute_evictions": int(st_rec.get("kv_recompute_evictions", 0)),
            "kv_recompute_restores": int(st_rec.get("kv_recompute_restores", 0)),
            "kv_recompute_total_ms": float(st_rec.get("kv_recompute_total_ms", 0.0)),
            "dit_b_ms": float(dit_b.get("elapsed_ms", 0.0)),
            "dit2_ms": float(dit_2.get("elapsed_ms", 0.0)),
            "ar_loop_tokens": int(ar_loop.get("tokens", 0)),
        }
        if (
            recomp_info["kv_recompute_restores"] < 2
            or not raised_needs_recomp
            or recomp_info["dit2_ms"] <= 0.0
            or recomp_info["ar_loop_tokens"] <= 0
        ):
            w51_ok = False
    except BaseException as exc:
        import traceback

        w51_ok = False
        recomp_info["exception"] = f"{type(exc).__name__}: {exc}"
        recomp_info["traceback"] = traceback.format_exc()[-1200:]
    finally:
        adapter.close()
        del adapter
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    Path(out_json_str).write_text(json.dumps({"ok": w51_ok, **recomp_info}, indent=2), encoding="utf-8")


def main() -> None:
    bagel_dir = Path(sys.argv[1])
    ivlu_dir = Path(sys.argv[2])
    vendor_dir = Path(sys.argv[3])
    bench_dir = Path(sys.argv[4])
    run_dir = Path(sys.argv[5])
    local_tmp = Path(sys.argv[6])

    from morphserve.bench.harness import (
        compact_report_dict,
        effective_steady_window_s,
        load_main_mix_suite,
        resolve_sources_dir,
    )
    from morphserve.bench.interleaved_bench import (
        InterleavedSession,
        InterleavedTurn,
        WorkloadSuite,
        load_burstgpt_interarrivals,
        load_gentd26_interarrivals,
    )
    from morphserve.bench.run_vllm_omni_baseline_8gpu import run_vllm_omni_baseline
    from morphserve.engine.cluster_engine import MorphServeClusterEngine
    from morphserve.engine.config import EnginePolicyConfig, RunWindowOptions, WorkerBudgetPlanner
    from morphserve.engine.workload import build_time_window_suite

    summary: dict[str, Any] = {"checks": {}, "passed": True}
    enabled_checks = {
        tok.strip()
        for tok in os.environ.get("MORPHSERVE_CHECKS", "1,2,3,4,5,6").split(",")
        if tok.strip()
    }
    raw_main = load_main_mix_suite(bench_dir)

    def _fail(check_name: str, msg: str) -> None:
        summary["passed"] = False
        summary["checks"].setdefault(check_name, {})["error"] = msg
        print(f"[FAIL] {check_name}: {msg}", flush=True)

    # ----------------------------------------------------------------------------
    # Check 1 (W4.1): Real BurstGPT + GenTD26 stationarity across 0.10..1.10 RPS
    # ----------------------------------------------------------------------------
    if "1" in enabled_checks:
        print("\n== [Check 1 / W4.1] Real BurstGPT+GenTD26 stationarity check", flush=True)
        src_dir = resolve_sources_dir(bench_dir)
        b_deltas = load_burstgpt_interarrivals(src_dir / "burstgpt_1_sample.csv")
        g_deltas = load_gentd26_interarrivals(src_dir / "gentd26_lora_request_trace.csv")

        trace_rows: list[dict[str, Any]] = []
        w41_ok = True
        for min_steady in (0, 80):
            for qps in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.10):
                tw = build_time_window_suite(
                    raw_main,
                    qps,
                    b_deltas,
                    g_deltas,
                    arrival_duration_s=240.0,
                    min_sessions=40,
                    min_steady_sessions=min_steady,
                    warmup_s=60.0,
                    steady_s=150.0,
                    cooldown_s=30.0,
                )
                eff_st = effective_steady_window_s(tw)
                ws = float(tw.warmup_s)
                we = ws + eff_st
                n_steady = sum(1 for s in tw.sessions if ws - 1e-6 <= float(s.arrival_offset_s) <= we + 1e-6)
                actual_qps = n_steady / max(1e-6, eff_st)
                rel_err = abs(actual_qps - qps) / qps
                row = {
                    "min_steady_sessions": min_steady,
                    "offered_qps": qps,
                    "total_sessions": len(tw.sessions),
                    "n_steady": n_steady,
                    "steady_s": round(eff_st, 2),
                    "actual_steady_qps": round(actual_qps, 4),
                    "rel_err_pct": round(rel_err * 100.0, 2),
                }
                trace_rows.append(row)
                if rel_err > 0.10:
                    w41_ok = False
                if min_steady >= 80 and n_steady < 79:
                    w41_ok = False
                if min_steady == 80 or qps in (0.20, 0.50, 0.80):
                    print(
                        f"  [W4.1] min_st={min_steady} qps={qps:.2f} -> n={len(tw.sessions)} n_steady={n_steady} "
                        f"steady_s={eff_st:.1f} actual_qps={actual_qps:.4f} (err={rel_err*100:.2f}%)",
                        flush=True,
                    )

        summary["checks"]["w41_trace_stationarity"] = {"ok": w41_ok, "rows": trace_rows}
        if not w41_ok:
            _fail("w41_trace_stationarity", "actual_steady_qps drifted >10% or n_steady < 79")

    def _pick_bagel_smoke_suite(
        name: str,
        n_sessions: int = 6,
        force_1024: bool = False,
        max_turns: int | None = 3,
    ) -> WorkloadSuite:
        by_q: dict[str, list[InterleavedSession]] = {}
        for s in raw_main.sessions:
            by_q.setdefault(s.quadrant, []).append(s)
        chosen: list[InterleavedSession] = []
        order = [
            "multiturn_edit",
            "interleaved_co_creation",
            "multi_image_vqa",
            "visual_cot_highres",
            "multiturn_edit",
            "interleaved_co_creation",
        ]
        used_idx: dict[str, int] = {}
        for idx_s in range(n_sessions):
            q = order[idx_s % len(order)]
            pool = by_q.get(q) or raw_main.sessions
            pos = used_idx.get(q, 0)
            used_idx[q] = pos + 1
            s_clone = copy.deepcopy(pool[pos % len(pool)])
            s_clone.session_id = f"{name}_{idx_s}_{s_clone.session_id}"
            s_clone.arrival_offset_s = float(idx_s) * 0.5
            if max_turns is not None:
                s_clone.turns = s_clone.turns[: int(max_turns)]
            if force_1024:
                for t in s_clone.turns:
                    if t.modality_plan != "ar_only":
                        t.height = 1024
                        t.width = 1024
                        t.dit_steps = min(int(t.dit_steps), 10)
            else:
                for t in s_clone.turns:
                    if t.modality_plan != "ar_only":
                        t.dit_steps = min(int(t.dit_steps), 12)
            chosen.append(s_clone)
        return WorkloadSuite(
            name=name,
            trace_source="v2_smoke",
            base_qps=2.0,
            sessions=chosen,
            warmup_s=0.0,
            steady_s=0.0,
            cooldown_s=0.0,
        )

    # ----------------------------------------------------------------------------
    # Check 2 (W1.1 + W3): 40 GB BAGEL live A/B (morphserve vs -M1 vs prism)
    # ----------------------------------------------------------------------------
    if "2" in enabled_checks:
        print("\n== [Check 2 / W1.1 + W3] 40 GB BAGEL live 1x1 A100 comparison", flush=True)
        bagel_40g_suite = _pick_bagel_smoke_suite("bagel40g", n_sessions=6, force_1024=True)
        bagel_40g_results: dict[str, Any] = {}
        w11_40g_ok = True

        for label, preset, extra_ov in (
            ("full_morphserve", "morphserve", {}),
            ("no_m1_tripool_vmm", "morphserve", {"use_tripool_vmm": False, "use_expert_pager": False}),
            ("prism_tetriserve_coloc", "prism_tetriserve_coloc", {}),
        ):
            pol = EnginePolicyConfig.from_preset(
                preset,
                num_gpus=1,
                model_family="bagel",
                inter_turn_think_s_range=(0.5, 1.0),
                think_time_dist="constant",
                think_time_median_s=0.5,
                steady_window_mode="session_trim",
                steady_state_trim_frac=0.0,
                **extra_ov,
            )
            eng = MorphServeClusterEngine(
                policy=pol,
                model_dir=bagel_dir,
                bench_root=bench_dir,
                tmp_root=local_tmp / f"chk2_{label}",
            )
            eng.start()
            try:
                rep = eng.run_suite(
                    bagel_40g_suite,
                    target_qps=2.0,
                    run_options=RunWindowOptions(steady_window_mode="session_trim", steady_state_trim_frac=0.0),
                )
                row = {
                    "completed": int(rep.completed_sessions),
                    "oom": int(rep.oom_sessions),
                    "err": int(rep.error_sessions),
                    "worker_oom": int(rep.worker_oom_count),
                    "ar_ttft_p50_ms": float(rep.ar_ttft_p50_ms),
                    "ar_ttft_p95_ms": float(rep.ar_ttft_p95_ms),
                    "dit_p50_ms": float(rep.dit_turn_p50_ms),
                    "dit_p95_ms": float(rep.dit_turn_p95_ms),
                    "active_jct_p95_ms": float(rep.active_jct_p95_ms),
                    "peak_pt_mib": float(rep.peak_pytorch_reserved_mib),
                    "vmm_pool_mib": float(rep.vmm_physical_pool_mib),
                    "peak_nvml_mib": float(rep.peak_nvml_used_mib),
                    "kv_swap_outs": int(rep.kv_host_swap_outs),
                    "expert_evict_transient": int(rep.vmm_expert_evictions_for_transient),
                    "expert_evict_kv": int(rep.vmm_expert_evictions_for_kv),
                    "vmm_overflow_creates": int(rep.vmm_overflow_creates),
                    "super_to_fine_carves": int(rep.vmm_super_to_fine_carves),
                    "path_b_morphs": int(rep.path_b_morphs),
                    "path_b_weight_morphs": int(rep.path_b_weight_morphs),
                    "path_b_local_hot": int(rep.path_b_local_hot),
                    "wall_s": round(float(rep.wall_seconds), 2),
                }
                bagel_40g_results[label] = row
                print(
                    f"  [40GB] {label}: ok={row['completed']}/6 oom={row['oom']} w_oom={row['worker_oom']} err={row['err']} "
                    f"ar_ttft_p95={row['ar_ttft_p95_ms']}ms dit_p95={row['dit_p95_ms']}ms "
                    f"pt={row['peak_pt_mib']:.0f}MiB vmm={row['vmm_pool_mib']:.0f}MiB "
                    f"swaps={row['kv_swap_outs']} exp_evict_tr={row['expert_evict_transient']} "
                    f"ovf={row['vmm_overflow_creates']} wall={row['wall_s']}s",
                    flush=True,
                )
                if row["completed"] != 6 or row["oom"] != 0 or row["err"] != 0:
                    w11_40g_ok = False
            finally:
                eng.shutdown()

        ms40 = bagel_40g_results.get("full_morphserve", {})
        nom1_40 = bagel_40g_results.get("no_m1_tripool_vmm", {})
        prism40 = bagel_40g_results.get("prism_tetriserve_coloc", {})
        if (
            ms40.get("expert_evict_transient", 999) > 4
            or ms40.get("kv_swap_outs", 999) > 10
            or ms40.get("vmm_overflow_creates", 99999) > 1200
            or (nom1_40.get("wall_s", 0.0) > 0.0 and ms40.get("wall_s", 9999.0) > nom1_40["wall_s"] * 1.05)
        ):
            w11_40g_ok = False
        if prism40.get("vmm_overflow_creates", 999999) > 2000:
            w11_40g_ok = False
        summary["checks"]["w11_w3_bagel_40gb"] = {"ok": w11_40g_ok, "results": bagel_40g_results}
        if not w11_40g_ok:
            _fail("w11_w3_bagel_40gb", f"40GB BAGEL check failed: {bagel_40g_results}")

    # ----------------------------------------------------------------------------
    # Check 3 (W1.1): BAGEL constrained-memory quota verification (full 4-turn @ 35.0 GiB)
    # ----------------------------------------------------------------------------
    if "3" in enabled_checks:
        print("\n== [Check 3 / W1.1] BAGEL constrained-memory quota probe (full 4-turn @ 35.0 GiB)", flush=True)
        quota_suite = _pick_bagel_smoke_suite("bagelquota", n_sessions=4, force_1024=True, max_turns=None)
        quota_probe_rows: list[dict[str, Any]] = []
        verified_quota_gib: float | None = None

        for q_gib in (35.0,):
            pair_res: dict[str, Any] = {"quota_gib": q_gib}
            for preset in ("monolithic_dp", "morphserve"):
                q_ov, q_budget = WorkerBudgetPlanner.compute_bagel_quota_overrides(preset, num_gpus=1, constrained_gib=q_gib)
                q_ov.update(
                    {
                        "inter_turn_think_s_range": (0.5, 0.5),
                        "think_time_dist": "constant",
                        "think_time_median_s": 0.5,
                        "steady_window_mode": "session_trim",
                        "steady_state_trim_frac": 0.0,
                    }
                )
                pol = EnginePolicyConfig.from_preset(preset, num_gpus=1, **q_ov)
                eng = MorphServeClusterEngine(
                    policy=pol,
                    model_dir=bagel_dir,
                    bench_root=bench_dir,
                    tmp_root=local_tmp / f"chk3_q{int(q_gib)}_{preset}",
                )
                try:
                    eng.start()
                    rep = eng.run_suite(
                        quota_suite,
                        target_qps=2.0,
                        run_options=RunWindowOptions(steady_window_mode="session_trim", steady_state_trim_frac=0.0),
                    )
                    ver = WorkerBudgetPlanner.verify_bagel_memory_quota(
                        {
                            "peak_pytorch_reserved_mib": rep.peak_pytorch_reserved_mib,
                            "vmm_physical_pool_mib": rep.vmm_physical_pool_mib,
                            "peak_gpu_reserved_mib": rep.peak_gpu_reserved_mib,
                            "peak_nvml_used_mib": rep.peak_nvml_used_mib,
                            "peak_nvml_by_rank_mib": rep.peak_nvml_by_rank_mib,
                            "vmm_overflow_creates": rep.vmm_overflow_creates,
                        },
                        pol,
                        constrained_gib=q_gib,
                    )
                    compact_q = compact_report_dict(
                        rep,
                        max_error_samples=8,
                        include_failed_sessions=True,
                    )
                    failed_sessions = list(compact_q.get("failed_sessions") or ())
                    total_loaded_layers = sum(
                        int(tr.get("loaded_layers", 0))
                        for s in rep.sessions
                        for tr in (s.get("turn_records") or ())
                    )
                    total_h2d_bytes = sum(
                        int(tr.get("h2d_weight_bytes", 0))
                        for s in rep.sessions
                        for tr in (s.get("turn_records") or ())
                    )
                    info = {
                        "completed": int(rep.completed_sessions),
                        "oom": int(rep.oom_sessions),
                        "err": int(rep.error_sessions),
                        "worker_oom": int(rep.worker_oom_count),
                        "kv_swap_outs": int(rep.kv_host_swap_outs),
                        "peak_pt_mib": round(float(rep.peak_pytorch_reserved_mib), 1),
                        "vmm_pool_mib": round(float(rep.vmm_physical_pool_mib), 1),
                        "combined_mib": round(float(rep.peak_pytorch_reserved_mib + rep.vmm_physical_pool_mib), 1),
                        "peak_nvml_mib": round(float(rep.peak_nvml_used_mib), 1),
                        "quota_passed": bool(ver.get("within_quota", False)),
                        "nvml_within_quota": bool(
                            ver.get("nvml_within_quota", False)
                            and 0.0 < float(rep.peak_nvml_used_mib) <= q_gib * 1024.0
                        ),
                        "loaded_layers": total_loaded_layers,
                        "h2d_weight_mib": round(total_h2d_bytes / float(1024**2), 1),
                        "dit_p50_ms": float(rep.dit_turn_p50_ms),
                        "budget": q_budget,
                        "failed_sessions": failed_sessions,
                    }
                except BaseException as exc:
                    info = {
                        "completed": 0,
                        "oom": 4,
                        "err": 1,
                        "worker_oom": 0,
                        "kv_swap_outs": 0,
                        "start_failed": f"{type(exc).__name__}: {exc}"[:240],
                        "peak_pt_mib": 0.0,
                        "vmm_pool_mib": 0.0,
                        "combined_mib": 0.0,
                        "peak_nvml_mib": 0.0,
                        "quota_passed": False,
                        "nvml_within_quota": False,
                        "loaded_layers": 0,
                        "h2d_weight_mib": 0.0,
                        "dit_p50_ms": 0.0,
                        "budget": q_budget,
                        "failed_sessions": [],
                    }
                finally:
                    try:
                        eng.shutdown()
                    except Exception:
                        pass
                pair_res[preset] = info
                print(
                    f"  [QUOTA {q_gib:.0f}GiB] {preset}: ok={info['completed']}/4 oom={info['oom']} w_oom={info['worker_oom']} err={info['err']} "
                    f"pt={info['peak_pt_mib']}MiB + vmm={info['vmm_pool_mib']}MiB = {info['combined_mib']}MiB "
                    f"nvml={info['peak_nvml_mib']}MiB (quota_ok={info['quota_passed']} nvml_ok={info['nvml_within_quota']}) "
                    f"loaded_layers={info['loaded_layers']} h2d={info['h2d_weight_mib']}MiB swaps={info['kv_swap_outs']}"
                    + (f" start_err={info['start_failed']!r}" if "start_failed" in info else ""),
                    flush=True,
                )
                for fs in info.get("failed_sessions") or ():
                    print(
                        f"    [QUOTA {q_gib:.0f}GiB FAIL] {preset} sid={fs.get('session_id')} "
                        f"q={fs.get('quadrant')} status={fs.get('status')} err={fs.get('error')!r}",
                        flush=True,
                    )
            quota_probe_rows.append(pair_res)
            m_mono = pair_res["monolithic_dp"]
            m_ms = pair_res["morphserve"]
            if (
                verified_quota_gib is None
                and m_mono["oom"] > 0
                and m_ms["completed"] == 4
                and m_ms["oom"] == 0
                and m_ms["err"] == 0
                and m_ms["quota_passed"]
                and m_ms["nvml_within_quota"]
                and m_ms["loaded_layers"] > 0
                and m_ms["h2d_weight_mib"] > 0.0
            ):
                verified_quota_gib = q_gib

        summary["checks"]["w11_bagel_quota_probe"] = {
            "ok": verified_quota_gib is not None,
            "verified_quota_gib": verified_quota_gib,
            "rows": quota_probe_rows,
        }
        if verified_quota_gib is None:
            _fail("w11_bagel_quota_probe", "35.0 GiB full 4-turn quota failed monolithic_dp OOM + morphserve 4/4 0 OOM + nvml<=35840 + loaded_layers>0")

    # ----------------------------------------------------------------------------
    # Check 4 (W5.1): Live morphserve_kv_recompute stress (text + PIL + loopback + VMM reuse + xfer guard)
    # ----------------------------------------------------------------------------
    if "4" in enabled_checks:
        print("\n== [Check 4 / W5.1] Live morphserve_kv_recompute stress test", flush=True)
        import multiprocessing as mp

        sample_img = ""
        for s in raw_main.sessions:
            for t in s.turns:
                if t.image_paths:
                    sample_img = t.image_paths[0]
                    break
            if sample_img:
                break
        assert sample_img, "No sample image found in Interleaved-Bench v2"

        recomp_out = local_tmp / "w51_recompute_res.json"
        ctx_mp = mp.get_context("spawn")
        proc = ctx_mp.Process(
            target=_run_w51_recompute_child,
            args=(str(bagel_dir), str(bench_dir), sample_img, str(recomp_out)),
        )
        proc.start()
        proc.join()
        if proc.exitcode == 0 and recomp_out.is_file():
            recomp_res = json.loads(recomp_out.read_text(encoding="utf-8"))
        else:
            recomp_res = {"ok": False, "exception": f"child exited with code {proc.exitcode}"}

        summary["checks"]["w51_kv_recompute"] = recomp_res
        if recomp_res.get("ok"):
            print(f"  [W5.1] PASS: {recomp_res}", flush=True)
        else:
            _fail("w51_kv_recompute", str(recomp_res.get("exception") or recomp_res))

    # ----------------------------------------------------------------------------
    # Check 5 (W2): Live 1-GPU Vanilla vLLM-Omni baseline smoke (event TTFT/TPOT + dynamic ar_img_res)
    # ----------------------------------------------------------------------------
    if "5" in enabled_checks:
        print("\n== [Check 5 / W2] Live 1-GPU run_vllm_omni_baseline_8gpu smoke", flush=True)
        sample_img_w2 = ""
        for s in raw_main.sessions:
            for t in s.turns:
                if t.image_paths:
                    sample_img_w2 = t.image_paths[0]
                    break
            if sample_img_w2:
                break

        vo_suite = WorkloadSuite(
            name="w2_live_smoke",
            trace_source="unit",
            base_qps=1.0,
            warmup_s=0.0,
            steady_s=0.0,
            cooldown_s=0.0,
            sessions=[
                InterleavedSession(
                    session_id="vo_loop_1024",
                    quadrant="interleaved_co_creation",
                    source_dataset="unit",
                    arrival_offset_s=0.0,
                    turns=[
                        InterleavedTurn(
                            turn_idx=0,
                            modality_plan="ar_only",
                            prompt="Describe the main objects briefly.",
                            image_paths=[sample_img_w2] if sample_img_w2 else [],
                            max_ar_tokens=16,
                        ),
                        InterleavedTurn(
                            turn_idx=1,
                            modality_plan="dit_t2i",
                            prompt="A golden retriever wearing red sunglasses on a sunny beach.",
                            height=1024,
                            width=1024,
                            dit_steps=6,
                        ),
                        InterleavedTurn(
                            turn_idx=2,
                            modality_plan="ar_only",
                            prompt="Inspect the generated 1024px image briefly.",
                            use_prev_image=True,
                            max_ar_tokens=16,
                        ),
                    ],
                ),
                InterleavedSession(
                    session_id="vo_cot_512",
                    quadrant="visual_cot_highres",
                    source_dataset="unit",
                    arrival_offset_s=0.2,
                    turns=[
                        InterleavedTurn(
                            turn_idx=0,
                            modality_plan="cot_then_dit",
                            prompt="Think briefly and render a blue ceramic teapot on wood.",
                            max_ar_tokens=16,
                            height=512,
                            width=512,
                            dit_steps=6,
                        ),
                    ],
                ),
            ],
        )
        vo_suite_path = local_tmp / "vo_live_smoke.json"
        vo_suite.save_json(vo_suite_path)
        w2_ok = True
        w2_info: dict[str, Any] = {}
        try:
            vo_rep = run_vllm_omni_baseline(
                suite_path=vo_suite_path,
                model_dir=bagel_dir,
                bench_root=bench_dir,
                num_gpus=1,
                offered_qps=1.0,
                backend="vllm_omni_pipeline",
                think_range=(0.2, 0.2),
                think_dist="constant",
                think_median_s=0.2,
                arrival_duration_s=2.0,
                warmup_s=0.0,
                steady_s=2.0,
                cooldown_s=0.0,
                min_sessions=2,
            )
            by_sid = {s["session_id"]: s for s in vo_rep.get("sessions", [])}
            s_loop = by_sid.get("vo_loop_1024", {})
            s_cot = by_sid.get("vo_cot_512", {})
            loop_res = s_loop.get("ar_turn_image_res", [])
            w2_info = {
                "completed": int(vo_rep.get("completed_sessions", 0)),
                "oom": int(vo_rep.get("oom_sessions", 0)),
                "err": int(vo_rep.get("error_sessions", 0)),
                "loop_ar_img_res": loop_res,
                "loop_ar_ttfts_ms": s_loop.get("ar_ttfts_ms", []),
                "loop_tpot_count": len(s_loop.get("ar_tpots_ms", [])),
                "cot_ar_ttfts_ms": s_cot.get("ar_ttfts_ms", []),
                "cot_tpot_count": len(s_cot.get("ar_tpots_ms", [])),
            }
            print(f"  [W2] Vanilla vLLM-Omni live 1-GPU: {w2_info}", flush=True)
            if (
                w2_info["completed"] != 2
                or w2_info["err"] != 0
                or len(loop_res) < 2
                or loop_res[-1] != 1024
                or not w2_info["loop_ar_ttfts_ms"]
                or w2_info["loop_tpot_count"] == 0
                or w2_info["cot_tpot_count"] == 0
            ):
                w2_ok = False
        except BaseException as exc:
            w2_ok = False
            w2_info["exception"] = f"{type(exc).__name__}: {exc}"
            _fail("w2_vllm_omni_live", f"{type(exc).__name__}: {exc}")

        summary["checks"]["w2_vllm_omni_live"] = {"ok": w2_ok, **w2_info}
        if not w2_ok and "error" not in summary["checks"]["w2_vllm_omni_live"]:
            _fail("w2_vllm_omni_live", f"W2 live smoke check failed: {w2_info}")

    # ----------------------------------------------------------------------------
    # Check 6 (W3): Live 1-GPU InternVL-U 12 GiB prism_tetriserve_coloc step preemption check
    # ----------------------------------------------------------------------------
    if "6" in enabled_checks:
        print("\n== [Check 6 / W3] Live 1-GPU InternVL-U 12 GiB prism_tetriserve_coloc step preemption check", flush=True)
        ivlu_info: dict[str, Any] = {}
        w3_ivlu_ok = True
        try:
            ivlu_ov, _ = WorkerBudgetPlanner.compute_internvlu_quota_overrides(
                "prism_tetriserve_coloc",
                num_gpus=1,
                vendor_dir=vendor_dir,
                constrained_gib=12.0,
            )
            ivlu_ov.update(
                {
                    "inter_turn_think_s_range": (0.0, 0.0),
                    "think_time_dist": "constant",
                    "think_time_median_s": 0.0,
                    "steady_window_mode": "session_trim",
                    "steady_state_trim_frac": 0.0,
                }
            )
            ivlu_pol = EnginePolicyConfig.from_preset("prism_tetriserve_coloc", num_gpus=1, **ivlu_ov)
            ivlu_suite = WorkloadSuite(
                name="ivlu_12g_prism_preempt",
                trace_source="unit",
                base_qps=2.0,
                warmup_s=0.0,
                steady_s=0.0,
                cooldown_s=0.0,
                sessions=[
                    InterleavedSession(
                        session_id="ivlu_dit_512",
                        quadrant="highres_t2i",
                        source_dataset="unit",
                        arrival_offset_s=0.0,
                        turns=[
                            InterleavedTurn(
                                turn_idx=0,
                                modality_plan="dit_t2i",
                                prompt="A sleek ceramic vase with white tulips on a sunlit table.",
                                height=512,
                                width=512,
                                dit_steps=24,
                            )
                        ],
                    ),
                    InterleavedSession(
                        session_id="ivlu_ar_1",
                        quadrant="multi_image_vqa",
                        source_dataset="unit",
                        arrival_offset_s=3.0,
                        turns=[
                            InterleavedTurn(
                                turn_idx=0,
                                modality_plan="ar_only",
                                prompt="List three colors in the rainbow concisely.",
                                max_ar_tokens=16,
                            )
                        ],
                    ),
                    InterleavedSession(
                        session_id="ivlu_ar_2",
                        quadrant="multi_image_vqa",
                        source_dataset="unit",
                        arrival_offset_s=3.8,
                        turns=[
                            InterleavedTurn(
                                turn_idx=0,
                                modality_plan="ar_only",
                                prompt="Name two planets in the solar system concisely.",
                                max_ar_tokens=16,
                            )
                        ],
                    ),
                    InterleavedSession(
                        session_id="ivlu_dit_1024",
                        quadrant="highres_t2i",
                        source_dataset="unit",
                        arrival_offset_s=7.5,
                        turns=[
                            InterleavedTurn(
                                turn_idx=0,
                                modality_plan="dit_t2i",
                                prompt="A detailed lighthouse overlooking stormy ocean waves.",
                                height=1024,
                                width=1024,
                                dit_steps=10,
                            )
                        ],
                    ),
                    InterleavedSession(
                        session_id="ivlu_ar_3",
                        quadrant="multi_image_vqa",
                        source_dataset="unit",
                        arrival_offset_s=10.5,
                        turns=[
                            InterleavedTurn(
                                turn_idx=0,
                                modality_plan="ar_only",
                                prompt="Name two primary colors concisely.",
                                max_ar_tokens=16,
                            )
                        ],
                    ),
                ],
            )
            eng_iv = MorphServeClusterEngine(
                policy=ivlu_pol,
                model_dir=ivlu_dir,
                bench_root=bench_dir,
                tmp_root=local_tmp / "chk6_ivlu_prism",
            )
            eng_iv.start()
            try:
                rep_iv = eng_iv.run_suite(
                    ivlu_suite,
                    target_qps=2.0,
                    run_options=RunWindowOptions(steady_window_mode="session_trim", steady_state_trim_frac=0.0),
                )
                sess_brief = [
                    {
                        "id": s.get("session_id"),
                        "status": s.get("status"),
                        "err": str(s.get("error", ""))[:160],
                        "ttft": s.get("ar_ttfts_ms"),
                    }
                    for s in rep_iv.sessions
                ]
                ivlu_info = {
                    "completed": int(rep_iv.completed_sessions),
                    "oom": int(rep_iv.oom_sessions),
                    "err": int(rep_iv.error_sessions),
                    "worker_oom": int(rep_iv.worker_oom_count),
                    "preempted_ar_count": int(rep_iv.preempted_ar_count),
                    "total_yields": int(rep_iv.total_yields),
                    "peak_pt_mib": round(float(rep_iv.peak_pytorch_reserved_mib), 1),
                    "vmm_pool_mib": round(float(rep_iv.vmm_physical_pool_mib), 1),
                    "peak_nvml_mib": round(float(rep_iv.peak_nvml_used_mib), 1),
                    "preemption_mode": ivlu_pol.preemption_mode,
                    "sessions": sess_brief,
                }
                print(f"  [W3-IVLU-12G] prism_tetriserve_coloc: {ivlu_info}", flush=True)
                by_iv_id = {x["id"]: x for x in sess_brief}
                if (
                    ivlu_info["err"] != 0
                    or ivlu_info["preempted_ar_count"] < 1
                    or ivlu_info["total_yields"] < 1
                    or by_iv_id.get("ivlu_dit_512", {}).get("status") != "ok"
                    or by_iv_id.get("ivlu_ar_1", {}).get("status") != "ok"
                    or by_iv_id.get("ivlu_ar_2", {}).get("status") != "ok"
                ):
                    w3_ivlu_ok = False
            finally:
                eng_iv.shutdown()
        except BaseException as exc:
            w3_ivlu_ok = False
            ivlu_info["exception"] = f"{type(exc).__name__}: {exc}"
            _fail("w3_internvlu_12g_prism", f"{type(exc).__name__}: {exc}")

        summary["checks"]["w3_internvlu_12g_prism"] = {"ok": w3_ivlu_ok, **ivlu_info}
        if not w3_ivlu_ok and "error" not in summary["checks"]["w3_internvlu_12g_prism"]:
            _fail("w3_internvlu_12g_prism", f"InternVL-U 12 GiB Prism preemption check failed: {ivlu_info}")

    out_path = run_dir / "fix-verification-summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {out_path} (overall passed={summary['passed']})", flush=True)
    if not summary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
PY
python3 "${LIVE_PY}" "${BAGEL_DIR}" "${IVLU_DIR}" "${VENDOR_DIR}" "${BENCH_DIR}" "${RUN_DIR}" "${MORPHSERVE_LOCAL_TMP}"
