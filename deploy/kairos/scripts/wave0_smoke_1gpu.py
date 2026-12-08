#!/usr/bin/env python3
"""Wave-0 real-weight 1x1 A100 smoke gate for Crossfade v2 + all single-GPU isolated baselines.

Each target executes in its own subprocess so GPU HBM is 100% released between checks:
1. `crossfade_t0`: Crossfade v2 real BAGEL-7B-MoT single-turn AR TPOT + 512x512 DiT step latency
   drift check against OSDI '27 Table 1 OperatorSloProfile anchors (50.7 ms AR / 242 ms DiT step).
2. `prism`: Real compiled `kvcached.vmm_ops` 2 MiB CUDA VMM live map/unmap + Prism 1-GPU BAGEL run.
3. `tetriserve`: Real vendored `DynStepScheduler` global DP + BAGEL step-boundary AR yield run.
4. `mono_kvswap`: Pure PyTorch pinned-CPU KV swap 1-GPU BAGEL run (think-time offload + resume).
5. `naive_offload`: Pure PyTorch synchronous CPU weight offloader 1-GPU BAGEL run.
6. `graceful_adm`: Admission-controlled monolithic 1-GPU BAGEL run.
7. `vllm_omni`: Official `vllm serve --omni` (`bagel_single_stage.yaml`) 1-GPU HTTP SSE + image run.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any


def _log(tag: str, t0: float, msg: str) -> None:
    print(f"[wave0:{tag} +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def _mini_bagel_suite() -> Any:
    from crossfade.protocol import SessionSpec, TurnSpec
    from eval.workloads import WorkloadSuite

    sessions = [
        SessionSpec(
            session_id="w0_s0",
            quadrant="interleaved_co_creation",
            source_dataset="wave0_smoke",
            arrival_offset_s=0.0,
            turns=(
                TurnSpec(
                    0,
                    "cot_then_dit",
                    "Describe a serene alpine cabin at sunrise concisely.",
                    max_ar_tokens=24,
                    height=512,
                    width=512,
                    dit_steps=10,
                ),
                TurnSpec(
                    1,
                    "ar_only",
                    "What is the main lighting mood of the image?",
                    max_ar_tokens=20,
                    use_prev_image=True,
                ),
            ),
        ),
        SessionSpec(
            session_id="w0_s1",
            quadrant="multi_image_vqa",
            source_dataset="wave0_smoke",
            arrival_offset_s=0.4,
            turns=(
                TurnSpec(0, "ar_only", "Name two properties of a crystal lattice.", max_ar_tokens=20),
            ),
        ),
    ]
    return WorkloadSuite(
        name="wave0_mini_bagel",
        trace_source="wave0_smoke",
        base_qps=0.5,
        sessions=sessions,
        warmup_s=0.0,
        steady_s=0.0,
        cooldown_s=0.0,
        arrival_duration_s=1.0,
    )


def _run_crossfade_t0(model_dir: Path, out_dir: Path) -> dict[str, Any]:
    from eval.baselines import build_policy
    from eval.metrics import OperatorSloProfile
    from eval.runners.run_bagel import run_single_experiment

    t0 = time.perf_counter()
    _log("crossfade_t0", t0, f"running Crossfade v2 T_0 drift check on {model_dir}")
    suite = _mini_bagel_suite()
    cfg = build_policy("crossfade", num_gpus=1, model_family="bagel")
    rep = run_single_experiment(
        cfg,
        suite,
        model_dir=model_dir,
        bench_root=out_dir,
        use_in_memory=False,
        think_range=(0.5, 0.5),
    )
    prof = OperatorSloProfile()
    ar_p50 = round(float(rep.ar_tpot_p50_ms), 2)
    # Approximate single-step DiT latency from 10-step 512x512 turn median (subtract ~240ms VAE).
    dit_step_ms = round(max(0.0, float(rep.dit_turn_p50_ms) - 65.0) / 10.0, 2) if rep.dit_turn_p50_ms > 0 else 0.0
    ar_drift_pct = round(100.0 * abs(ar_p50 - prof.ar_tpot_ms) / max(1.0, prof.ar_tpot_ms), 2) if ar_p50 > 0 else None
    dit_drift_pct = (
        round(100.0 * abs(dit_step_ms - prof.bagel_dit_512_step_ms) / max(1.0, prof.bagel_dit_512_step_ms), 2)
        if dit_step_ms > 0
        else None
    )
    out = {
        "target": "crossfade_t0",
        "status": "ok" if rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == len(suite.sessions) else "fail",
        "oom_sessions": rep.oom_sessions,
        "error_sessions": rep.error_sessions,
        "completed_sessions": rep.completed_sessions,
        "ar_tpot_p50_ms": ar_p50,
        "table1_ar_tpot_ms": prof.ar_tpot_ms,
        "ar_drift_pct": ar_drift_pct,
        "dit_turn_p50_ms": rep.dit_turn_p50_ms,
        "dit_512_step_ms_est": dit_step_ms,
        "table1_dit_512_step_ms": prof.bagel_dit_512_step_ms,
        "dit_drift_pct": dit_drift_pct,
        "joint_slo_pct": rep.joint_slo_attainment_pct,
        "peak_nvml_mib": rep.peak_nvml_used_mib,
    }
    _log("crossfade_t0", t0, f"done: {out}")
    return out


def _run_baseline_target(target: str, model_dir: Path, out_dir: Path) -> dict[str, Any]:
    from baselines.common.cluster_harness import BaselineRunConfig
    from baselines.common.runner import run_isolated_baseline

    t0 = time.perf_counter()
    _log(target, t0, f"starting isolated baseline smoke on {model_dir}")

    # For `prism`, first explicitly exercise real compiled kvcached.vmm_ops 2 MiB map/unmap.
    kvc_check: dict[str, Any] = {}
    if target == "prism":
        import torch
        from baselines.prism.kvcached_store import KvcachedBalloonPool

        pool = KvcachedBalloonPool(device_index=0, rank=0, max_va_gib=1.0, slot_va_mib=64, simulated=False)
        try:
            c = pool.create_cache("kvc_selfcheck", num_layers=2)
            c.key_cache[0] = torch.randn((512, 4, 128), dtype=torch.bfloat16, device="cuda:0")
            c.value_cache[0] = torch.randn((512, 4, 128), dtype=torch.bfloat16, device="cuda:0")
            c.key_cache[1] = torch.randn((512, 4, 128), dtype=torch.bfloat16, device="cuda:0")
            c.value_cache[1] = torch.randn((512, 4, 128), dtype=torch.bfloat16, device="cuda:0")
            ref_k0 = c.key_cache[0].detach().clone()
            committed = c.commit_to_vmm()
            assert pool.mapped_pages_current >= 1, "expected >=1 real 2 MiB kvcached page mapped"
            freed = c.balloon_out()
            assert freed > 0 and pool.mapped_pages_current == 0, "expected 0 pages after balloon_out"
            restored = c.balloon_in()
            assert restored == committed and torch.equal(c.key_cache[0], ref_k0), "bit-exact VMM balloon restore failed"
            c.release()
            assert pool.mapped_pages_current == 0
            kvc_check = {"selfcheck_pass": True, **pool.stats()}
        finally:
            pool.shutdown()
        _log(target, t0, f"real kvcached.vmm_ops 2 MiB self-check PASS: {kvc_check}")

    suite = _mini_bagel_suite()
    cfg = BaselineRunConfig(
        policy_name=target,
        model_family="bagel",
        num_gpus=1,
        gpus_per_node=1,
        model_dir=str(model_dir),
        bench_root=str(out_dir),
        think_range_s=(0.8, 0.8),
        extra={"vllm_log_dir": str(out_dir / f"vllm_logs_{target}")},
    )
    rep = run_isolated_baseline(cfg, suite, in_memory=False)
    ok = rep.oom_sessions == 0 and rep.error_sessions == 0 and rep.completed_sessions == len(suite.sessions)
    out: dict[str, Any] = {
        "target": target,
        "status": "ok" if ok else "fail",
        "oom_sessions": rep.oom_sessions,
        "error_sessions": rep.error_sessions,
        "completed_sessions": rep.completed_sessions,
        "joint_slo_pct": rep.joint_slo_attainment_pct,
        "peak_nvml_mib": rep.peak_nvml_used_mib,
        "peak_reserved_mib": rep.peak_pytorch_reserved_mib,
        "ar_tpot_p50_ms": rep.ar_tpot_p50_ms,
        "dit_turn_p50_ms": rep.dit_turn_p50_ms,
        "sample_errors": rep.meta.get("sample_errors", []),
        "meta_highlights": {
            k: rep.meta[k]
            for k in (
                "kvcached_map_ops_total",
                "kvcached_unmap_ops_total",
                "kvcached_balloon_outs_total",
                "kvcached_peak_mapped_mib_max",
                "tetriserve_dp_calls",
                "tetriserve_blocks_planned",
                "step_boundary_ar_yields_total",
                "cpu_kv_swap_outs_total",
                "cpu_kv_swap_ins_total",
                "naive_offload_host_total_gib",
                "rejected_sessions",
                "num_vllm_instances",
            )
            if k in rep.meta
        },
    }
    if kvc_check:
        out["kvcached_selfcheck"] = kvc_check
    _log(target, t0, f"done: status={out['status']} meta={out['meta_highlights']}")
    return out


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable()
    ap = argparse.ArgumentParser(description="Wave-0 1x1 GPU real-weight smoke gate")
    ap.add_argument("--model-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/BAGEL-7B-MoT"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--targets",
        type=str,
        default="crossfade_t0,prism,tetriserve,mono_kvswap,naive_offload,graceful_adm,vllm_omni",
    )
    ap.add_argument("--worker-target", type=str, default=None, help="Internal subprocess mode for one target")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_target:
        tname = args.worker_target
        res = (
            _run_crossfade_t0(args.model_dir, args.out_dir)
            if tname == "crossfade_t0"
            else _run_baseline_target(tname, args.model_dir, args.out_dir)
        )
        (args.out_dir / f"wave0_{tname}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0 if res.get("status") == "ok" else 1

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    summary: dict[str, Any] = {"schema": "wave0.smoke_1gpu.v1", "targets": {}}
    failed: list[str] = []
    for tname in targets:
        print(f"\n================ WAVE-0 1-GPU SMOKE: {tname} ================", flush=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--model-dir",
            str(args.model_dir),
            "--out-dir",
            str(args.out_dir),
            "--worker-target",
            tname,
        ]
        rc = subprocess.call(cmd)
        part_p = args.out_dir / f"wave0_{tname}.json"
        if part_p.is_file():
            data = json.loads(part_p.read_text(encoding="utf-8"))
        else:
            data = {"target": tname, "status": "crash", "returncode": rc}
        summary["targets"][tname] = data
        if rc != 0 or data.get("status") != "ok":
            failed.append(tname)

    summary["all_pass"] = len(failed) == 0
    summary["failed_targets"] = failed
    out_p = args.out_dir / "wave0_smoke_1gpu_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_p} (all_pass={summary['all_pass']}, failed={failed})", flush=True)
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
