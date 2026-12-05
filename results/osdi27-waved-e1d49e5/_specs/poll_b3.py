#!/usr/bin/env python3
"""Single-shot HTTP poller for Wave D Batch 3 (2x8 16-GPU) via kairos_api."""

from __future__ import annotations

import json
import sys

sys.path.insert(0, "/mnt/e/000_code/zyd-2026/kairos-toolkit/tools")
import kairos_api  # noqa: E402

NS = "user-jjjkairos"
JOB = "ms-waved-b3-16g-e1d49e5"

KEYWORDS = (
    "ENV CHECK",
    "BUILD_INFO_VERIFIED",
    "RUNTIME_FACTS_AUGMENTED",
    "==== [WAVED-B3",
    "[WAVED-B3-",
    "STORAGE SUMMARY",
    "ALL DONE",
    "Traceback",
    "Error:",
    "RuntimeError",
    "Exception",
    "OOM",
)


def main() -> None:
    kairos_api.login()
    st, body = kairos_api.req("GET", f"/api/jobs/{NS}/{JOB}")
    if not isinstance(body, dict):
        print(f"job GET failed ({st}): {body}")
        return
    pods = body.get("pods") or []
    print(
        f"=== {JOB} state={body.get('state')} replicas={body.get('replicas')} "
        f"gpus={body.get('total_gpus')} created={body.get('created_at')} ==="
    )
    for pod in pods:
        pname = pod.get("name")
        print(
            f"  pod={pname} phase={pod.get('phase')} node={pod.get('node')} restarts={pod.get('restarts')}"
        )
    for pod in pods:
        pname = pod.get("name")
        lst, lbody = kairos_api.req("GET", f"/api/jobs/{NS}/{JOB}/logs?pod={pname}&tail=10000")
        lines = lbody.get("lines", []) if isinstance(lbody, dict) else []
        oom_warns = sum(1 for ln in lines if "CUDACachingAllocator" in ln)
        print(f"\n--- {pname} (http={lst}, lines={len(lines)}, cuda_alloc_oom_warns={oom_warns}) ---")
        highlights = [
            ln for ln in lines
            if "CUDACachingAllocator" not in ln and any(k in ln for k in KEYWORDS)
        ]
        for ln in highlights[-50:]:
            print("  *", ln)
        print("  -- last 6 lines --")
        for ln in lines[-6:]:
            print("   ", ln)


if __name__ == "__main__":
    main()
