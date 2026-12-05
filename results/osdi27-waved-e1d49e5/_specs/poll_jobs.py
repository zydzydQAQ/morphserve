#!/usr/bin/env python3
"""Single-shot HTTP poller for Wave D Batch 1 jobs via kairos_api."""

from __future__ import annotations

import sys

sys.path.insert(0, "/mnt/e/000_code/zyd-2026/kairos-toolkit/tools")
import kairos_api  # noqa: E402

JOBS = ("ms-waved-b1a-e1d49e5-8g",)
NS = "user-jjjkairos"


def main() -> None:
    kairos_api.login()
    for name in JOBS:
        st, body = kairos_api.req("GET", f"/api/jobs/{NS}/{name}")
        pods = body.get("pods", []) if isinstance(body, dict) else []
        node = pods[0].get("node") if pods else None
        phase = pods[0].get("phase") if pods else None
        restarts = pods[0].get("restarts") if pods else None
        state = body.get("state") if isinstance(body, dict) else body
        print(f"=== {name} state={state} phase={phase} node={node} restarts={restarts} (http={st}) ===")
        lst, lbody = kairos_api.req("GET", f"/api/jobs/{NS}/{name}/logs?tail=10000")
        lines = lbody.get("lines", []) if isinstance(lbody, dict) else []
        print(f"  total_lines_fetched={len(lines)}")
        highlights = [
            ln for ln in lines
            if any(
                tok in ln
                for tok in (
                    "[WAVED-SUMMARY]",
                    "[WAVED-ERROR]",
                    "[WAVED-GPU-CLEAN]",
                    "==== [",
                    "Traceback",
                    "Error:",
                    "Exception",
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
