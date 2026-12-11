#!/usr/bin/env python3
"""Parallel HTTP-Range HuggingFace model downloader with strict online & offline LFS SHA256 verification."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.parse
import urllib.request

HASH_CHUNK_SIZE = 4 * 1024 * 1024
DEFAULT_RANGE_CHUNK_MIB = 16


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _get_json(url: str, timeout: int = 60) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "crossfade-fetch/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def safe_destination(root: Path, filename: str) -> Path:
    rel = Path(filename)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"unsafe model filename: {filename!r}")
    dest = root.joinpath(rel)
    if dest.resolve() != root.resolve() and root.resolve() not in dest.resolve().parents:
        raise ValueError(f"model path escapes destination: {filename!r}")
    return dest


def fetch_tree(endpoint: str, repo_id: str, revision: str) -> tuple[str, list[dict]]:
    base = endpoint.rstrip("/")
    resolved_rev = _get_json(f"{base}/api/models/{repo_id}/revision/{urllib.parse.quote(revision, safe='')}").get("sha") or revision  # type: ignore[union-attr]
    files: list[dict] = []

    def walk(sub: str = "") -> None:
        suffix = f"/{urllib.parse.quote(sub, safe='/')}" if sub else ""
        for item in _get_json(f"{base}/api/models/{repo_id}/tree/{resolved_rev}{suffix}"):  # type: ignore[union-attr]
            if item.get("type") == "directory":
                walk(item["path"])
            elif item.get("type") == "file":
                files.append(item)

    walk()
    files.sort(key=lambda x: x["path"])
    return str(resolved_rev), files


def download_file_range_parallel(
    url: str, dest: Path, expected_size: int, *, workers: int = 16, chunk_mib: int = DEFAULT_RANGE_CHUNK_MIB
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if expected_size < 8 * 1024 * 1024:
        req = urllib.request.Request(url, headers={"User-Agent": "crossfade-fetch/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        part.replace(dest)
        return

    chunk_bytes = chunk_mib * 1024 * 1024
    num_chunks = (expected_size + chunk_bytes - 1) // chunk_bytes
    fd = os.open(str(part), os.O_CREAT | os.O_RDWR, 0o666)
    stop_ev = threading.Event()
    try:
        os.ftruncate(fd, expected_size)

        def fetch_chunk(idx: int) -> None:
            start = idx * chunk_bytes
            end = min(expected_size - 1, (idx + 1) * chunk_bytes - 1)
            need = end - start + 1
            for attempt in range(1, 13):
                if stop_ev.is_set():
                    raise RuntimeError("cancelled")
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "crossfade-fetch/2.0", "Range": f"bytes={start}-{end}"}
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        buf = resp.read()
                    if len(buf) != need:
                        raise IOError(f"short chunk {idx}: {len(buf)} != {need}")
                    written = 0
                    mv = memoryview(buf)
                    while written < need:
                        n = os.pwrite(fd, mv[written:], start + written)
                        written += n
                    return
                except Exception:
                    if attempt == 12:
                        raise
                    time.sleep(min(15.0, float(attempt)))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(fetch_chunk, i) for i in range(num_chunks)]
            for fut in as_completed(futs):
                fut.result()
        os.fsync(fd)
    except Exception:
        stop_ev.set()
        raise
    finally:
        os.close(fd)
    part.replace(dest)


def sync_and_verify_repo(
    endpoint: str,
    repo_id: str,
    revision: str,
    dest: Path,
    *,
    workers: int = 16,
    chunk_mib: int = DEFAULT_RANGE_CHUNK_MIB,
    verify_only: bool = False,
) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    resolved_rev, tree_files = fetch_tree(endpoint, repo_id, revision)
    manifest_files, total_bytes = [], 0
    for item in tree_files:
        rel_path, expected_size = item["path"], item.get("size")
        lfs_sha = (item.get("lfs") or {}).get("oid") or (item.get("lfs") or {}).get("sha256")
        local_file = safe_destination(dest, rel_path)
        need_dl = True
        actual_sha = ""
        if local_file.is_file() and (expected_size is None or local_file.stat().st_size == expected_size):
            actual_sha = sha256_file(local_file)
            if not lfs_sha or actual_sha == lfs_sha:
                need_dl = False
        if need_dl:
            if verify_only:
                raise RuntimeError(f"missing or invalid file in --verify-only mode: {local_file}")
            url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/{resolved_rev}/{urllib.parse.quote(rel_path, safe='/')}"
            download_file_range_parallel(url, local_file, int(expected_size), workers=workers, chunk_mib=chunk_mib)
            actual_sha = sha256_file(local_file)
            if lfs_sha and actual_sha != lfs_sha:
                local_file.unlink(missing_ok=True)
                raise RuntimeError(f"LFS SHA256 mismatch for {rel_path}")
        sz = local_file.stat().st_size
        manifest_files.append({"path": rel_path, "bytes": sz, "sha256": actual_sha, "lfs_sha256": lfs_sha})
        total_bytes += sz

    manifest = {
        "schema": "crossfade.model-manifest.v1",
        "repo_id": repo_id,
        "resolved_revision": resolved_rev,
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "files": manifest_files,
    }
    (dest / "MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_model_dir(dest: Path, expected_revision: str | None = None) -> dict:
    """Offline cryptographic verification of `dest` against `MODEL_MANIFEST.json`."""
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
    ap = argparse.ArgumentParser(description="Parallel HTTP-Range HF downloader + online/offline SHA256 verifier")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--verify-only", action="store_true", help="Online verify against remote HF tree without downloading")
    ap.add_argument("--verify-offline", action="store_true", help="Offline verify against local MODEL_MANIFEST.json")
    args = ap.parse_args(argv)
    if args.verify_offline:
        print(json.dumps(verify_model_dir(args.dest, args.revision)), flush=True)
        return 0
    if not args.repo_id or not args.revision:
        ap.error("--repo-id and --revision are required unless --verify-offline is set")
    m = sync_and_verify_repo(
        args.endpoint, args.repo_id, args.revision, args.dest, workers=args.max_workers, verify_only=args.verify_only
    )
    print(json.dumps({"status": "verified", "repo_id": m["repo_id"], "files": m["file_count"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
