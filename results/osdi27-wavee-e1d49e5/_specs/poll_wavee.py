#!/usr/bin/env python3
"""Single-shot HTTP poller for Wave E jobs via kairos_api (no SSH loops)."""

from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "/mnt/e/000_code/zyd-2026/kairos-toolkit/tools")
import kairos_api  # noqa: E402

ORIGINAL_JOBS = ("ms-wavee-e1-e1d49e5-8g", "ms-wavee-e2-e1d49e5-8g")
RESUME_JOBS = ("ms-wavee-e1r-e1d49e5-8g", "ms-wavee-e2r-e1d49e5-8g")
NS = "user-jjjkairos"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", nargs="*", help="Explicit Kairos job names (defaults to original E1/E2)")
    ap.add_argument("--resume", action="store_true", help="Poll resume jobs (ms-wavee-e1r/e2r)")
    ap.add_argument("--all", action="store_true", help="Poll original + resume jobs")
    ap.add_argument("--tail", type=int, default=10000)
    ap.add_argument("--compact", action="store_true", help="Print concise 2-4 line progress per job")
    args = ap.parse_args()

    if args.jobs:
        jobs = tuple(args.jobs)
    elif args.all:
        jobs = ORIGINAL_JOBS + RESUME_JOBS
    elif args.resume:
        jobs = RESUME_JOBS
    else:
        jobs = ORIGINAL_JOBS

    kairos_api.login()
    for name in jobs:
        st, body = kairos_api.req("GET", f"/api/jobs/{NS}/{name}")
        if st != 200 or not isinstance(body, dict):
            print(f"=== {name} http={st} (not found or error) ===")
            continue
        pods = body.get("pods", [])
        node = pods[0].get("node") if pods else None
        phase = pods[0].get("phase") if pods else None
        restarts = pods[0].get("restarts") if pods else None
        state = body.get("state")
        lst, lbody = kairos_api.req("GET", f"/api/jobs/{NS}/{name}/logs?tail={int(args.tail)}")
        lines = lbody.get("lines", []) if isinstance(lbody, dict) else []
        oom_warns = sum(1 for ln in lines if "memory allocation failed with OOM" in ln)
        preset_cnt = sum(1 for ln in lines if "[WAVEE-PRESET]" in ln)
        summary_cnt = sum(1 for ln in lines if "[WAVEE-SUMMARY]" in ln)
        if args.compact:
            starts = [ln for ln in lines if "START tag=" in ln or "[WAVEE-SUBRUN]" in ln]
            sums = [ln for ln in lines if ln.startswith("[WAVEE-SUMMARY]")]
            alerts = [
                ln
                for ln in lines
                if any(k in ln for k in ("[WAVEE-ERROR]", "StorageStopLineError", "Traceback", "AssertionError", "ALL DONE", "stop line reached"))
            ]
            print(f"{name}: state={state} phase={phase} node={node} restarts={restarts} lines={len(lines)} summaries={summary_cnt} oom_retries={oom_warns}")
            if starts:
                print("  cur:", starts[-1])
            if sums:
                print("  last_sum:", sums[-1])
            for a in alerts[-3:]:
                print("  ALERT:", a)
            continue
        print(f"=== {name} state={state} phase={phase} node={node} restarts={restarts} (http={st}) ===")
        print(f"  lines={len(lines)} presets={preset_cnt} summaries={summary_cnt} cuda_oom_retries={oom_warns}")
        highlights = [
            ln
            for ln in lines
            if any(
                tok in ln
                for tok in (
                    "PRE-GATE",
                    "BUILD_INFO_VERIFIED",
                    "[WAVEE-SUMMARY]",
                    "[WAVEE-ERROR]",
                    "[WAVEE-GPU-CLEAN]",
                    "==== [",
                    "Traceback",
                    "StorageStopLineError",
                    "AssertionError",
                    "STORAGE SUMMARY",
                    "ALL DONE",
                )
            )
        ]
        for ln in highlights[-40:]:
            print("  *", ln)
        print("  -- last 5 lines --")
        for ln in lines[-5:]:
            print("   ", ln)


if __name__ == "__main__":
    main()
