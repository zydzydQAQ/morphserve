#!/usr/bin/env python3
"""Offline cryptographic verification of a downloaded model directory against MODEL_MANIFEST.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.fetch_hf import sha256_file


def verify_model_dir(dest: Path, expected_revision: str | None = None) -> dict:
    mp = dest / "MODEL_MANIFEST.json"
    if not mp.is_file():
        raise RuntimeError(f"missing MODEL_MANIFEST.json in {dest}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if expected_revision and manifest.get("resolved_revision") != expected_revision:
        raise RuntimeError(f"revision mismatch: {manifest.get('resolved_revision')} != {expected_revision}")
    total = 0
    for item in manifest["files"]:
        rel = Path(item["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError(f"unsafe path in manifest: {item['path']!r}")
        p = dest / rel
        if not p.is_file() or p.stat().st_size != item["bytes"]:
            raise RuntimeError(f"missing or size mismatch: {p}")
        sha = sha256_file(p)
        if sha != item["sha256"] or (item.get("lfs_sha256") and sha != item["lfs_sha256"]):
            raise RuntimeError(f"SHA256 mismatch for {p}")
        total += item["bytes"]
    if total != manifest["total_bytes"]:
        raise RuntimeError("total bytes mismatch")
    return {
        "status": "verified",
        "repo_id": manifest.get("repo_id"),
        "revision": manifest.get("resolved_revision"),
        "files": len(manifest["files"]),
        "total_bytes": total,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify model directory checksums offline")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--revision", default=None)
    args = ap.parse_args(argv)
    print(json.dumps(verify_model_dir(args.dest, args.revision)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
