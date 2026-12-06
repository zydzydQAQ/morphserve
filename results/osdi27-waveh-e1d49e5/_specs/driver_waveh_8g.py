#!/usr/bin/env python3
"""Wave H 1x8 GPU targeted R1/R2 P1 closure driver (KAIROS_BUILD=e1d49e5).

Runs sequentially inside one 1x8 A100 job:
  1. h1_tri2mib_35g_guard_off   : 35.0 GiB BAGEL q=0.80 guard-OFF with uniform super_handle_mib=2
                                  (isolates dual-tier 2+64 MiB super-handles vs uniform 2 MiB inside TriPool-VMM)
  2. h2_bagel40g_q080_guard_off : 40 GB BAGEL q=0.80 guard-OFF Crossfade on same physical node
                                  (in-pair 1x8 guard-OFF scaling denominator for Wave G3 16-GPU Ethernet)
  3. h3_eager_bi_bagel_1x1      : 1x1 A100 live eager-mode batch_invariant_decode overhead & bit-exactness
                                  across B in {1, 2, 4, 8} on production BagelExecutionInterceptor (ctx=1024)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import traceback
from typing import Any

from morphserve.bench.harness import (
    BenchmarkRunner,
    compute_sustainable_qps_summary,
    load_main_mix_suite,
    local_tmp_base,
)
from morphserve.bench.run_phase2_bagel_main import (
    DEFAULT_ARRIVAL_DURATION_S,
    DEFAULT_COOLDOWN_S,
    DEFAULT_MIN_SESSIONS,
    DEFAULT_STEADY_S,
    DEFAULT_WARMUP_S,
    SINGLE_POINT_REFERENCE_POLICIES,
    _attach_quota_verification,
    _load_dual_traces,
    _policy_with_optional_bagel_quota,
    _v2_time_window_policy_overrides,
    _window_run_opts,
)
from morphserve.engine.config import EnginePolicyConfig
from morphserve.engine.workload import build_time_window_suite

DEFAULT_MAX_USED_GIB = 850
DEFAULT_MAX_PCT = 85


class StorageStopLineError(RuntimeError):
    """Hard shared-storage stop line breach."""


def check_shared_storage(
    shared_root: str = "/shared",
    max_used_gib: int = DEFAULT_MAX_USED_GIB,
    max_pct: int = DEFAULT_MAX_PCT,
) -> tuple[int, int]:
    out = subprocess.check_output(["df", "-BG", shared_root], text=True).splitlines()[-1].split()
    used = int(out[2].rstrip("G"))
    pct = int(out[4].rstrip("%"))
    if used > int(max_used_gib) or pct >= int(max_pct):
        raise StorageStopLineError(
            f"shared storage stop line reached on {shared_root}: used={used}G pct={pct}% "
            f"(limit <= {max_used_gib}G and < {max_pct}%)"
        )
    return used, pct


def atomic_write_json(path: Path, data: dict[str, Any], *, max_used_gib: int, max_pct: int) -> Path:
    check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def copy_part_metadata(out_dir: Path, run_dir: Path, *, max_used_gib: int, max_pct: int) -> None:
    check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("BUILD_INFO.json", "runtime-facts.json"):
        src = run_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)


def post_policy_cleanup(tmp_tag: str, max_wait_s: float = 30.0) -> None:
    gc.collect()
    shutil.rmtree(local_tmp_base() / tmp_tag, ignore_errors=True)
    shm_root = Path("/dev/shm")
    if shm_root.is_dir():
        for entry in shm_root.glob("ms_shm_*"):
            try:
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                pass
    deadline = time.monotonic() + float(max_wait_s)
    last_mem, last_apps = "", ""
    while True:
        try:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                text=True,
            ).strip()
            mem = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
                text=True,
            ).strip()
            last_apps, last_mem = apps, mem
            mibs = []
            for ln in mem.splitlines():
                parts = ln.split(",")
                if len(parts) >= 2:
                    try:
                        mibs.append(int(parts[1].strip().split()[0]))
                    except ValueError:
                        pass
            if not apps and mibs and max(mibs) <= 10:
                break
        except Exception as exc:
            print(f"[WAVEH-CLEAN] nvidia-smi check failed after {tmp_tag}: {exc}", flush=True)
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(1.0)
    joined = " | ".join(line.strip() for line in last_mem.splitlines())
    app_note = f" apps={last_apps!r}" if last_apps else " apps=none"
    print(f"[WAVEH-CLEAN] after {tmp_tag}: {joined}{app_note}", flush=True)


def make_report(
    *,
    part: str,
    tag: str,
    cfg: EnginePolicyConfig,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    gpu_memory_quota_mib: float | None,
    qps: float,
    total_sessions: int,
    compact_rows: list[dict[str, Any]],
    run_id: str,
    status_override: str | None = None,
    error_detail: str | None = None,
) -> dict[str, Any]:
    if status_override is not None:
        status = status_override
    else:
        status = (
            "ok"
            if (compact_rows and all(int(r.get("error_sessions", 1)) == 0 for r in compact_rows))
            else "check_failed"
        )
    rep: dict[str, Any] = {
        "schema": "morphserve.osdi27.m23_suite_a.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "waveh_part": part,
        "waveh_tag": tag,
        "kairos_run_id": run_id,
        "enable_dit_slo_preempt_guard": bool(cfg.enable_dit_slo_preempt_guard),
        "super_handle_mib": int(cfg.super_handle_mib),
        "effective_policy_config": cfg.to_dict(),
        "num_gpus": int(num_gpus),
        "steady_window_mode": "time",
        "arrival_duration_s": float(DEFAULT_ARRIVAL_DURATION_S),
        "warmup_s": float(DEFAULT_WARMUP_S),
        "steady_s": float(DEFAULT_STEADY_S),
        "cooldown_s": float(DEFAULT_COOLDOWN_S),
        "min_sessions": int(DEFAULT_MIN_SESSIONS),
        "min_steady_sessions": int(min_steady_sessions),
        "max_sessions_cap": None,
        "gpu_memory_quota_mib": None if gpu_memory_quota_mib is None else float(gpu_memory_quota_mib),
        "seed": 2026,
        "sessions_by_qps": {str(float(qps)): int(total_sessions)},
        "ablation_sessions_per_point": 0,
        "ablation_design": "leave_one_out_vs_full_morphserve",
        "single_point_references": list(SINGLE_POINT_REFERENCE_POLICIES),
        "think_time_config": {
            "dist": v2_ov["think_time_dist"],
            "range_s": list(v2_ov["inter_turn_think_s_range"]),
            "median_s": v2_ov["think_time_median_s"],
            "sigma": v2_ov["think_time_sigma"],
        },
        "qps_points": [float(qps)],
        "ablation_qps": float(qps),
        "sustainable_qps_summary": compute_sustainable_qps_summary(compact_rows) if compact_rows else {},
        "qps_sweep": compact_rows,
        "ablations": [],
        "ablation_all_off_ref": None,
        "status": status,
    }
    if error_detail is not None:
        rep["error"] = error_detail
    return rep


def run_suite_cell(
    *,
    part: str,
    tag: str,
    cfg: EnginePolicyConfig,
    q_budget: dict[str, float] | None,
    qps: float,
    quota_mib: float | None,
    model_dir: Path,
    bench_root: Path,
    out_root: Path,
    run_dir: Path,
    run_id: str,
    num_gpus: int,
    min_steady_sessions: int,
    v2_ov: dict[str, Any],
    max_used_gib: int,
    max_pct: int,
) -> int:
    raw_main = load_main_mix_suite(bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root)
    suite = build_time_window_suite(
        raw_main,
        float(qps),
        burst_deltas,
        gentd_deltas,
        arrival_duration_s=DEFAULT_ARRIVAL_DURATION_S,
        min_sessions=DEFAULT_MIN_SESSIONS,
        min_steady_sessions=int(min_steady_sessions),
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )
    out_dir = out_root / part
    copy_part_metadata(out_dir, run_dir, max_used_gib=max_used_gib, max_pct=max_pct)
    used, pct = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
    out_path = out_dir / tag / "m23-suite-a-report.json"
    tmp_tag = f"ms_waveh_{part}_{tag}"
    print(
        f"==== [{part}] START tag={tag} policy={cfg.policy_name} guard={cfg.enable_dit_slo_preempt_guard} "
        f"vmm={cfg.use_tripool_vmm} super_handle_mib={cfg.super_handle_mib} quota={cfg.gpu_memory_quota_mib} "
        f"/shared={used}G({pct}%) ====",
        flush=True,
    )
    runner = BenchmarkRunner(model_dir=model_dir, bench_root=bench_root, tmp_root_base=local_tmp_base())
    failures = 0
    try:
        with runner.session(cfg, tmp_tag=tmp_tag) as sess:
            _, compact = sess.run_compact(
                suite,
                target_qps=float(qps),
                run_options=_window_run_opts(suite),
                max_error_samples=5,
                include_cdf_outcomes=True,
                include_failed_sessions=True,
                attach_init_shmem=True,
            )
        compact["seed"] = 2026
        compact["waveh_tag"] = tag
        compact["enable_dit_slo_preempt_guard"] = bool(cfg.enable_dit_slo_preempt_guard)
        compact["super_handle_mib"] = int(cfg.super_handle_mib)
        compact["kairos_run_id"] = run_id
        if quota_mib is not None:
            _attach_quota_verification(compact, cfg, quota_mib, q_budget)
        rep = make_report(
            part=part,
            tag=tag,
            cfg=cfg,
            num_gpus=num_gpus,
            min_steady_sessions=min_steady_sessions,
            v2_ov=v2_ov,
            gpu_memory_quota_mib=quota_mib,
            qps=qps,
            total_sessions=len(suite.sessions),
            compact_rows=[compact],
            run_id=run_id,
        )
        atomic_write_json(out_path, rep, max_used_gib=max_used_gib, max_pct=max_pct)
        qv = compact.get("quota_verification") if isinstance(compact.get("quota_verification"), dict) else {}
        print(
            f"[WAVEH-SUMMARY] part={part} tag={tag} policy={cfg.policy_name} guard={cfg.enable_dit_slo_preempt_guard} "
            f"super_mib={cfg.super_handle_mib} qps={qps:.2f} "
            f"sess_slo={compact.get('joint_slo_attainment_pct')}% turn_slo={compact.get('steady_turn_slo_attainment_pct')}% "
            f"tps={compact.get('steady_turn_slo_goodput_rps')} "
            f"ar_slo={compact.get('steady_ar_slo_attainment_pct')}%/{compact.get('steady_turn_ar_slo_attainment_pct')}% "
            f"dit_slo={compact.get('steady_dit_slo_attainment_pct')}%/{compact.get('steady_turn_dit_slo_attainment_pct')}% "
            f"ttft_p95={compact.get('ar_ttft_p95_ms')}ms tpot_p95={compact.get('ar_tpot_p95_ms')}ms "
            f"dit_p95={compact.get('dit_turn_p95_ms')}ms jct_p95={compact.get('active_jct_p95_ms')}ms "
            f"surv={compact.get('steady_state_survival_pct')}% oom={compact.get('steady_oom_sessions')}/{compact.get('oom_sessions')} "
            f"err={compact.get('error_sessions')} swaps={compact.get('kv_host_swap_outs')} swap_sess={compact.get('kv_host_swap_sessions')} "
            f"carves={compact.get('vmm_super_to_fine_carves')} coalesces={compact.get('vmm_fine_to_super_coalesces')} "
            f"reload_layers={compact.get('vmm_expert_reload_layers')} "
            f"nvml_peak={compact.get('peak_nvml_used_mib')}MiB quota_ok={qv.get('within_quota')} wall_s={compact.get('wall_seconds')}",
            flush=True,
        )
        if int(compact.get("error_sessions", 0)) != 0:
            failures += 1
    except StorageStopLineError:
        raise
    except Exception as exc:
        failures += 1
        print(f"[WAVEH-ERROR] part={part} tag={tag} exc={exc!r}\n{traceback.format_exc()}", flush=True)
        err_rep = make_report(
            part=part,
            tag=tag,
            cfg=cfg,
            num_gpus=num_gpus,
            min_steady_sessions=min_steady_sessions,
            v2_ov=v2_ov,
            gpu_memory_quota_mib=quota_mib,
            qps=qps,
            total_sessions=len(suite.sessions),
            compact_rows=[],
            run_id=run_id,
            status_override="exception",
            error_detail=f"{type(exc).__name__}: {exc}",
        )
        atomic_write_json(out_path, err_rep, max_used_gib=max_used_gib, max_pct=max_pct)
    finally:
        post_policy_cleanup(tmp_tag)
    return failures


def run_eager_bi_probe(
    *,
    model_dir: Path,
    out_root: Path,
    run_dir: Path,
    run_id: str,
    max_used_gib: int,
    max_pct: int,
) -> int:
    """Measure live 1x1 A100 eager-mode batch_invariant_decode overhead & bit-exactness on BAGEL-7B-MoT."""
    import torch
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache
    from morphserve.bench.probe_m4_cudagraph_sensitivity import (
        _StaticKvBagelArRunner,
        _deterministic_row_kv,
        _time_cuda_fn_ms,
    )
    from morphserve.kernels.batch_invariant_gemm import has_triton_cuda_backend
    from morphserve.models.bagel_loader import load_bagel_pipeline
    from morphserve.worker.bagel_interceptor import BagelExecutionInterceptor

    part = "h3_eager_bi_bagel_1x1"
    out_dir = out_root / part
    copy_part_metadata(out_dir, run_dir, max_used_gib=max_used_gib, max_pct=max_pct)
    used, pct = check_shared_storage(max_used_gib=max_used_gib, max_pct=max_pct)
    print(f"==== [{part}] START 1x1 A100 eager batch_invariant_decode probe /shared={used}G({pct}%) ====", flush=True)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    pipeline = load_bagel_pipeline(model_dir, device_index=0)
    batch_sizes = (1, 2, 4, 8)
    ctx_len = 1024
    seed = 2026
    warmup = 5
    iters = 30

    num_layers = len(pipeline.bagel.language_model.model.layers)
    first_attn = pipeline.bagel.language_model.model.layers[0].self_attn
    num_kv_heads = int(first_attn.num_kv_heads)
    head_dim = int(first_attn.head_dim)

    def _measure_ic(bi_flag: bool, bsz: int) -> tuple[dict[str, float], torch.Tensor]:
        ic = BagelExecutionInterceptor(pipeline, batch_invariant_decode=bi_flag)
        ic.install()
        caches, tok_list, pos_list = [], [], []
        for bi in range(bsz):
            c = NaiveCache(num_layers)
            for lidx in range(num_layers):
                rk, rv = _deterministic_row_kv(
                    layer_idx=lidx,
                    row_idx=bi,
                    num_kv_heads=num_kv_heads,
                    ctx_len=ctx_len,
                    head_dim=head_dim,
                    device=device,
                    dtype=torch.bfloat16,
                    seed=seed,
                )
                c.key_cache[lidx] = rk.permute(1, 0, 2).contiguous()
                c.value_cache[lidx] = rv.permute(1, 0, 2).contiguous()
            caches.append(c)
            tok_list.append(torch.tensor([1000 + 37 * bi], dtype=torch.long, device=device))
            pos_list.append(torch.tensor([ctx_len], dtype=torch.long, device=device))

        # Exactness snapshot on fresh KV
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = ic.forward_ar_step_batch(tok_list, pos_list, caches, update_past_key_values=True, return_logits=True)
        torch.cuda.synchronize(device)
        logits = out[0] if isinstance(out, tuple) else out
        if isinstance(logits, list):
            logits_cpu = torch.cat([t.detach().cpu().clone() for t in logits], dim=0)
        else:
            logits_cpu = logits.detach().cpu().clone()
        for c in caches:
            for lidx in range(num_layers):
                c.key_cache[lidx] = c.key_cache[lidx][:ctx_len]
                c.value_cache[lidx] = c.value_cache[lidx][:ctx_len]

        def _run_one() -> None:
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ic.forward_ar_step_batch(tok_list, pos_list, caches, update_past_key_values=True, return_logits=False)
            for c in caches:
                for lidx in range(num_layers):
                    c.key_cache[lidx] = c.key_cache[lidx][:ctx_len]
                    c.value_cache[lidx] = c.value_cache[lidx][:ctx_len]

        timing = _time_cuda_fn_ms(_run_one, device, warmup=warmup, iters=iters)
        del caches, tok_list, pos_list, ic
        gc.collect()
        torch.cuda.empty_cache()
        return timing, logits_cpu

    # Collect B=1 per-row reference for BI bit-exactness check via _StaticKvBagelArRunner
    bi_b1_rows = []
    stock_b1_rows = []
    for ridx in range(max(batch_sizes)):
        for use_bi, acc in ((True, bi_b1_rows), (False, stock_b1_rows)):
            r1 = _StaticKvBagelArRunner(
                pipeline, batch_size=1, ctx_len=ctx_len, device=device, use_batch_invariant=use_bi, seed=seed, row_indices=[ridx]
            )
            with torch.inference_mode():
                r1.step_eager_static()
            torch.cuda.synchronize(device)
            acc.append(r1.static_logits_out.detach().cpu().clone())
            r1.release()
    gc.collect()
    torch.cuda.empty_cache()

    interceptor_rows: dict[str, Any] = {}
    static_eager_rows: dict[str, Any] = {}
    for bsz in batch_sizes:
        t_stock_ic, _ = _measure_ic(False, bsz)
        t_bi_ic, _ = _measure_ic(True, bsz)
        s_p50 = float(t_stock_ic["p50_ms"])
        b_p50 = float(t_bi_ic["p50_ms"])
        interceptor_rows[f"B={bsz}"] = {
            "stock_eager_p50_ms": round(s_p50, 3),
            "stock_eager_p95_ms": round(float(t_stock_ic["p95_ms"]), 3),
            "bi_eager_p50_ms": round(b_p50, 3),
            "bi_eager_p95_ms": round(float(t_bi_ic["p95_ms"]), 3),
            "delta_ms": round(b_p50 - s_p50, 3),
            "overhead_pct": round(((b_p50 / max(1e-6, s_p50)) - 1.0) * 100.0, 2),
        }

        r_st = _StaticKvBagelArRunner(pipeline, batch_size=bsz, ctx_len=ctx_len, device=device, use_batch_invariant=False, seed=seed)
        with torch.inference_mode():
            r_st.step_eager_static()
        torch.cuda.synchronize(device)
        st_logits = r_st.static_logits_out.detach().cpu().clone()
        t_st_static = _time_cuda_fn_ms(r_st.step_eager_static, device, warmup=warmup, iters=iters)
        r_st.release()

        r_bi = _StaticKvBagelArRunner(pipeline, batch_size=bsz, ctx_len=ctx_len, device=device, use_batch_invariant=True, seed=seed)
        with torch.inference_mode():
            r_bi.step_eager_static()
        torch.cuda.synchronize(device)
        bi_logits = r_bi.static_logits_out.detach().cpu().clone()
        t_bi_static = _time_cuda_fn_ms(r_bi.step_eager_static, device, warmup=warmup, iters=iters)
        r_bi.release()
        gc.collect()
        torch.cuda.empty_cache()

        ref_bi = torch.cat(bi_b1_rows[:bsz], dim=0)
        ref_st = torch.cat(stock_b1_rows[:bsz], dim=0)
        ss_p50 = float(t_st_static["p50_ms"])
        sb_p50 = float(t_bi_static["p50_ms"])
        static_eager_rows[f"B={bsz}"] = {
            "stock_eager_static_p50_ms": round(ss_p50, 3),
            "bi_eager_static_p50_ms": round(sb_p50, 3),
            "delta_ms": round(sb_p50 - ss_p50, 3),
            "overhead_pct": round(((sb_p50 / max(1e-6, ss_p50)) - 1.0) * 100.0, 2),
            "bi_b1_bit_exact": bool(torch.equal(bi_logits, ref_bi)),
            "bi_b1_max_abs_diff": round(float((bi_logits.float() - ref_bi.float()).abs().max().item()), 6),
            "cublas_b1_bit_exact": bool(torch.equal(st_logits, ref_st)),
            "cublas_b1_max_abs_diff": round(float((st_logits.float() - ref_st.float()).abs().max().item()), 6),
        }
        print(
            f"[WAVEH-BI-SUMMARY] B={bsz} ic_stock={s_p50:.2f}ms ic_bi={b_p50:.2f}ms ({interceptor_rows[f'B={bsz}']['overhead_pct']:+.2f}%, {b_p50-s_p50:+.2f}ms) | "
            f"static_stock={ss_p50:.2f}ms static_bi={sb_p50:.2f}ms ({static_eager_rows[f'B={bsz}']['overhead_pct']:+.2f}%) bi_exact={static_eager_rows[f'B={bsz}']['bi_b1_bit_exact']}",
            flush=True,
        )

    rep = {
        "schema": "morphserve.osdi27.eager_bi_probe.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "kairos_run_id": run_id,
        "triton_cuda_backend": bool(has_triton_cuda_backend()),
        "ctx_len": ctx_len,
        "batch_sizes": list(batch_sizes),
        "warmup": warmup,
        "iters": iters,
        "production_eager_interceptor": interceptor_rows,
        "static_kv_eager": static_eager_rows,
        "status": "ok",
    }
    atomic_write_json(out_dir / "eager-bi-probe-report.json", rep, max_used_gib=max_used_gib, max_pct=max_pct)
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--min-steady-sessions", type=int, default=80)
    ap.add_argument("--max-used-gib", type=int, default=DEFAULT_MAX_USED_GIB)
    ap.add_argument("--max-pct", type=int, default=DEFAULT_MAX_PCT)
    args = ap.parse_args()

    v2_ov = _v2_time_window_policy_overrides(
        warmup_s=DEFAULT_WARMUP_S,
        steady_s=DEFAULT_STEADY_S,
        cooldown_s=DEFAULT_COOLDOWN_S,
    )
    failures = 0

    # 1. H1: 35.0 GiB BAGEL q=0.80 guard-OFF with uniform super_handle_mib=2
    quota_mib = 35840.0
    cfg_2mib, q_budget = _policy_with_optional_bagel_quota(
        "morphserve", num_gpus=args.num_gpus, base_ov=v2_ov, gpu_memory_quota_mib=quota_mib
    )
    cfg_2mib = cfg_2mib.with_overrides(enable_dit_slo_preempt_guard=False, super_handle_mib=2)
    assert cfg_2mib.enable_dit_slo_preempt_guard is False
    assert int(cfg_2mib.super_handle_mib) == 2
    assert cfg_2mib.use_tripool_vmm is True and cfg_2mib.use_scoped_vae is True and cfg_2mib.use_expert_pager is True
    assert cfg_2mib.gpu_memory_quota_mib == quota_mib
    failures += run_suite_cell(
        part="h1_tri2mib_35g_guard_off",
        tag="morphserve_2mib_35g_guard_off",
        cfg=cfg_2mib,
        q_budget=q_budget,
        qps=0.80,
        quota_mib=quota_mib,
        model_dir=args.model_dir,
        bench_root=args.bench_root,
        out_root=args.out_root,
        run_dir=args.run_dir,
        run_id=args.run_id,
        num_gpus=args.num_gpus,
        min_steady_sessions=args.min_steady_sessions,
        v2_ov=v2_ov,
        max_used_gib=args.max_used_gib,
        max_pct=args.max_pct,
    )

    # 2. H2: 40 GB BAGEL q=0.80 guard-OFF Crossfade (in-pair 1x8 OFF->OFF denominator for G3)
    cfg_40g = EnginePolicyConfig.from_preset(
        "morphserve",
        num_gpus=args.num_gpus,
        enable_dit_slo_preempt_guard=False,
        **v2_ov,
    ).with_overrides(enable_dit_slo_preempt_guard=False)
    assert cfg_40g.enable_dit_slo_preempt_guard is False
    assert int(cfg_40g.super_handle_mib) == 64
    assert cfg_40g.gpu_memory_quota_mib is None
    failures += run_suite_cell(
        part="h2_bagel40g_q080_guard_off",
        tag="morphserve_40g_q080_guard_off",
        cfg=cfg_40g,
        q_budget=None,
        qps=0.80,
        quota_mib=None,
        model_dir=args.model_dir,
        bench_root=args.bench_root,
        out_root=args.out_root,
        run_dir=args.run_dir,
        run_id=args.run_id,
        num_gpus=args.num_gpus,
        min_steady_sessions=args.min_steady_sessions,
        v2_ov=v2_ov,
        max_used_gib=args.max_used_gib,
        max_pct=args.max_pct,
    )

    # 3. H3: 1x1 A100 eager-mode batch_invariant_decode probe
    try:
        failures += run_eager_bi_probe(
            model_dir=args.model_dir,
            out_root=args.out_root,
            run_dir=args.run_dir,
            run_id=args.run_id,
            max_used_gib=args.max_used_gib,
            max_pct=args.max_pct,
        )
    except Exception as exc:
        failures += 1
        print(f"[WAVEH-BI-ERROR] exc={exc!r}\n{traceback.format_exc()}", flush=True)

    print(f"==== [WAVEH] FINISHED total_failures={failures} ====", flush=True)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
