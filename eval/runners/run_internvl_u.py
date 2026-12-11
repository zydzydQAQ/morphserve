#!/usr/bin/env python3
"""8xA100 InternVL-U (`bridge_mllm_dit`) Dual-Regime (40 GB + 12 GiB co-paging) evaluation runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from crossfade.protocol import SessionSpec, TurnSpec
from eval.baselines import build_policy, compute_internvlu_quota_config, verify_quota_budget
from eval.metrics import compute_sustainable_qps
from eval.runners.run_bagel import run_single_experiment
from eval.workloads import POST_DIT_INSPECT_PROMPT, REFINEMENT_TEMPLATES, WorkloadSuite

_DEFAULT_PROMPTS = (
    "A cinematic minimalist Japanese tea room overlooking a snowy bamboo garden at dusk.",
    "Macro photograph of a mechanical watch movement with sapphire gears on dark slate.",
    "Watercolor architectural sketch of a coastal lighthouse under dramatic cumulus clouds.",
    "Studio product shot of a ceramic pour-over coffee dripper beside roasted beans.",
)


def build_internvlu_suite(num_sessions: int = 48, offered_qps: float = 1.6, highres_size: int = 1024) -> WorkloadSuite:
    """Build 2-4 turn interleaved `InternVL-U` (`bridge_mllm_dit`) workload suite."""
    sessions: list[SessionSpec] = []
    dt = 1.0 / max(0.1, float(offered_qps))
    t_off = 0.0
    for i in range(max(1, int(num_sessions))):
        if i > 0:
            t_off += dt * (0.25 if (i % 4 != 0) else 2.95)
        res = int(highres_size) if (i % 4 == 1) else 512
        prompt = _DEFAULT_PROMPTS[i % len(_DEFAULT_PROMPTS)]
        ref = REFINEMENT_TEMPLATES[i % len(REFINEMENT_TEMPLATES)]
        slot = i % 10
        if slot in (0, 2, 5, 8):
            turns = (
                TurnSpec(0, "ar_only", f"Plan visual framing concisely: {prompt}", max_ar_tokens=48),
                TurnSpec(1, "dit_t2i", prompt, height=res, width=res, dit_steps=16),
                TurnSpec(2, "ar_only", POST_DIT_INSPECT_PROMPT, max_ar_tokens=48, use_prev_image=True),
            )
            quad = "interleaved_co_creation"
        elif slot in (1, 4, 7):
            turns = (
                TurnSpec(0, "dit_t2i", prompt, height=res, width=res, dit_steps=16),
                TurnSpec(1, "ar_only", POST_DIT_INSPECT_PROMPT, max_ar_tokens=48, use_prev_image=True),
                TurnSpec(2, "dit_edit", ref, height=res, width=res, dit_steps=16, use_prev_image=True),
                TurnSpec(3, "ar_only", "Verify the requested refinement concisely.", max_ar_tokens=48, use_prev_image=True),
            )
            quad = "multiturn_edit"
        else:
            turns = (
                TurnSpec(0, "ar_only", "Compare compact bridge conditioning vs tight MoT KV shipping.", max_ar_tokens=48),
                TurnSpec(1, "ar_only", "Explain how sub-step preemption protects interactive AR TPOT.", max_ar_tokens=48),
            )
            quad = "multi_image_vqa"
        sessions.append(SessionSpec(f"ivlu_{i:03d}", quad, "internvlu_multiturn", round(t_off, 3), turns))
    span = round(sessions[-1].arrival_offset_s, 3) if sessions else 0.0
    w_s = round(min(20.0, span * 0.2), 3)
    return WorkloadSuite(
        name=f"internvlu_n{len(sessions)}_h{highres_size}",
        trace_source="burst_clustered_v2",
        base_qps=offered_qps,
        sessions=sessions,
        warmup_s=w_s,
        steady_s=round(max(0.0, span - w_s), 3),
        cooldown_s=0.0,
        arrival_duration_s=span,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crossfade InternVL-U dual-regime evaluation runner")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--vendor-dir", type=Path, default=None)
    ap.add_argument("--suite-json", type=Path, default=None)
    ap.add_argument("--export-suite-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--policies", type=str, default="crossfade")
    ap.add_argument("--qps", type=float, default=1.6)
    ap.add_argument("--qps-list", type=str, default="")
    ap.add_argument("--num-sessions", type=int, default=48)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--constrained-gib", type=float, default=None)
    ap.add_argument("--quota-gib", type=float, default=None)
    ap.add_argument("--dit-k", type=float, default=3.0)
    ap.add_argument("--think-lo", type=float, default=1.0)
    ap.add_argument("--think-hi", type=float, default=8.0)
    ap.add_argument("--think-median", type=float, default=3.0)
    ap.add_argument("--think-sigma", type=float, default=0.75)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--tag", type=str, default="internvl_u")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)

    eff_quota = args.quota_gib if args.quota_gib is not None else args.constrained_gib
    qps_list = [float(x) for x in args.qps_list.split(",") if x.strip()] if args.qps_list else [float(args.qps)]
    think_range = (0.0, 0.0) if (args.synthetic or args.no_think) else (args.think_lo, args.think_hi)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    quota_checks: list[dict[str, Any]] = []
    for qps in qps_list:
        if args.suite_json is not None and args.suite_json.is_file():
            suite = WorkloadSuite.load_json(args.suite_json)
        else:
            suite = build_internvlu_suite(args.num_sessions, qps)
        if args.export_suite_json is not None:
            args.export_suite_json.parent.mkdir(parents=True, exist_ok=True)
            suite.save_json(args.export_suite_json)
        for pname in (p.strip() for p in args.policies.split(",") if p.strip()):
            indiv = args.out_dir / f"{pname}_qps{qps:.2f}.json"
            if args.skip_existing and indiv.is_file():
                print(f"[eval.run_internvl_u] SKIP  existing {indiv}", flush=True)
                continue
            cfg = build_policy(
                pname,
                num_gpus=args.num_gpus,
                model_family="synthetic" if args.synthetic else "internvl_u",
                vendor_dir=str(args.vendor_dir) if args.vendor_dir else None,
                dit_slo_multiplier=float(args.dit_k),
            )
            budget = None
            if eff_quota is not None:
                cfg, budget = compute_internvlu_quota_config(cfg, constrained_gib=eff_quota)
            print(
                f"[eval.run_internvl_u] START policy={pname} qps={qps:.2f} gpus={args.num_gpus} quota_gib={eff_quota}",
                flush=True,
            )
            rep = run_single_experiment(
                cfg,
                suite,
                model_dir=args.model_dir,
                bench_root=args.model_dir,
                use_in_memory=args.synthetic,
                think_range=think_range,
                think_median_s=args.think_median,
                think_sigma=args.think_sigma,
                dit_k=float(args.dit_k),
            )
            reports.append(rep)
            rep.save_json(indiv)
            print(
                f"[eval.run_internvl_u] DONE  policy={pname} qps={qps:.2f} "
                f"joint_slo={rep.joint_slo_attainment_pct:.1f}% oom={rep.oom_sessions} -> {indiv}",
                flush=True,
            )
            if budget is not None:
                quota_checks.append({"policy": pname, "qps": qps, **verify_quota_budget(rep.to_dict(), budget)})

    out = args.out_dir / f"{args.tag}_report.json"
    out.write_text(
        json.dumps(
            {
                "schema": "crossfade.eval.internvl_u.v2",
                "sustainable_qps": compute_sustainable_qps(reports),
                "quota_checks": quota_checks,
                "runs": [r.to_dict() for r in reports],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
