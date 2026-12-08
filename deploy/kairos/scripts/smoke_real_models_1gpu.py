#!/usr/bin/env python3
"""Real-weight 1-GPU A100 smoke verification for BAGEL-7B-MoT and InternVL-U on Crossfade v2.

Runs each model in an isolated subprocess with LIVE unbuffered progress logging and `faulthandler`
watchdog traces so VRAM is cleanly released between models and any stall reports its exact stack.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import faulthandler
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def _log(tag: str, t0: float, msg: str) -> None:
    print(f"[{tag} +{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def _image_stats(path: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)
    return {
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std()), 2),
        "bytes": int(path.stat().st_size),
    }


def _smoke_bagel(model_dir: Path, out_dir: Path) -> dict[str, Any]:
    import torch

    from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
    from crossfade.models.bagel import BagelBackend
    from crossfade.runtime.memory import HbmBudgetManager, compute_vmm_max_pool_bytes
    from crossfade.runtime.preempt import PreemptionController
    from crossfade.runtime.vmm import TriPoolVmm
    from eval.exactness import is_degenerate_output

    t0 = time.perf_counter()
    _log("BAGEL", t0, f"loading pipeline from {model_dir} ...")
    cfg = ClusterConfig(
        name="smoke_bagel",
        num_gpus=1,
        gpus_per_node=1,
        model_family="bagel",
        vmm=VmmConfig(
            use_vmm=True,
            use_expert_pager=True,
            use_scoped_vae=True,
            use_cow_cfg=True,
            use_gpu_loopback=True,
            batch_invariant_decode=True,
            super_pool_mib=13312,
            fine_kv_pool_mib=1024,
            super_handle_mib=64,
            allow_overflow=True,
            kv_eviction_mode="swap",
        ),
        preempt=PreemptConfig(mode="layer_chunk"),
    )
    backend = BagelBackend(rank=0, config=cfg, model_dir=model_dir, bench_root=out_dir, device_index=0)
    assert backend._is_real_pipeline, "expected real vllm-omni BagelPipeline"
    assert backend.num_dit_layers() == 28, f"expected 28 BAGEL layers, got {backend.num_dit_layers()}"
    _log("BAGEL", t0, f"pipeline loaded; free/total GPU = {[round(x/(1024**3), 2) for x in torch.cuda.mem_get_info(0)]} GiB")

    backend.prepare_for_vmm_init()
    _log("BAGEL", t0, f"after prepare_for_vmm_init; free/total GPU = {[round(x/(1024**3), 2) for x in torch.cuda.mem_get_info(0)]} GiB")

    prof = backend.memory_profile()
    vmm = TriPoolVmm(cfg.vmm, device=0, simulated=False, max_pool_bytes=compute_vmm_max_pool_bytes(cfg.vmm, prof))
    budget = HbmBudgetManager(cfg.vmm, prof, vmm=vmm, device_index=0)
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    _log("BAGEL", t0, "TriPoolVmm initialized; binding runtime & ExpertPager ...")
    try:
        backend.bind_runtime(vmm=vmm, budget=budget, preempt=preempt, pacer=None)
        assert backend.pager.expert_id >= 0
        assert backend.resident_alpha() == 1.0
        _log("BAGEL", t0, f"runtime bound (expert_id={backend.pager.expert_id}, alpha={backend.resident_alpha()}); running AR #1 ...")

        ar1 = backend.run_ar(
            ctx_id="smoke_b0",
            prompt=(
                "You are a concise physics assistant helping design an educational science illustration. "
                "Explain clearly in one short sentence why solid ice floats on top of liquid water in winter lakes."
            ),
            max_tokens=20,
        )
        _log("BAGEL", t0, f"AR #1 done: ttft={ar1['ttft_ms']}ms, kv={ar1['kv_bytes']}B, bi_calls={backend.interceptor.batch_invariant_gemm_calls}, text={ar1['text'][:80]!r}")
        assert ar1["status"] == "ok", f"BAGEL AR1 failed: {ar1}"
        assert ar1["text"].strip(), f"BAGEL AR1 returned empty text: {ar1}"
        assert not is_degenerate_output(ar1["text"]), f"BAGEL AR1 degenerate text: {ar1['text']!r}"
        assert ar1["kv_bytes"] > 4096, f"BAGEL AR1 KV bytes too small: {ar1['kv_bytes']}"
        assert backend.interceptor is not None and backend.interceptor.batch_invariant_gemm_calls > 0

        img_path = out_dir / "smoke_bagel.png"
        _log("BAGEL", t0, "running 512x512 6-step DiT ...")
        dit = backend.run_dit(
            ctx_id="smoke_b0",
            prompt="A calm Japanese rock garden with red maple leaves in morning sunlight.",
            height=512,
            width=512,
            dit_steps=6,
            seed=42,
            save_image_path=str(img_path),
        )
        _log("BAGEL", t0, f"DiT done: dit_ms={dit['dit_ms']}, vae_ms={dit['vae_ms']}, cfg_merge={dit['cfg_merge_calls']}, cfg_attn={dit['cfg_shared_attn_calls']}, shared_len={dit['cfg_shared_prefix_len']}")
        assert dit["status"] == "ok", f"BAGEL DiT failed: {dit}"
        assert img_path.is_file(), f"BAGEL image missing at {img_path}"
        img_info = _image_stats(img_path)
        assert img_info["std"] > 1.0, f"BAGEL image appears degenerate: {img_info}"
        assert dit["cfg_merge_calls"] > 0 and dit["cfg_shared_attn_calls"] > 0, f"E1 CFG hooks did not fire: {dit}"

        sess = backend._get_session("smoke_b0")
        assert sess.last_u8_image is not None and torch.is_tensor(sess.last_u8_image)
        assert tuple(sess.last_u8_image.shape) == (3, 512, 512) and sess.last_u8_image.dtype == torch.uint8

        _log("BAGEL", t0, "running AR #2 with E2 GPU loopback (use_prev_image=True) ...")
        ar2 = backend.run_ar(
            ctx_id="smoke_b0",
            prompt="Describe the main elements shown in this image in one short sentence.",
            use_prev_image=True,
            max_tokens=16,
        )
        _log("BAGEL", t0, f"AR #2 done: ttft={ar2['ttft_ms']}ms, kv={ar2['kv_bytes']}B, text={ar2['text'][:80]!r}")
        assert ar2["status"] == "ok" and ar2["text"].strip(), f"BAGEL AR2 loopback failed: {ar2}"
        assert not is_degenerate_output(ar2["text"]), f"BAGEL AR2 degenerate text: {ar2['text']!r}"
        assert ar2["kv_bytes"] > ar1["kv_bytes"], "expected KV growth after E2 image loopback"

        _log("BAGEL", t0, "verifying Arena-1 KV host swap-out & bit-exact restore ...")
        k0_before = sess.cache.key_cache[0].clone()
        backend.mark_thinking("smoke_b0")
        assert sess.cache.is_swapped
        res_bytes = backend.ensure_ctx_resident("smoke_b0")
        assert res_bytes > 0 and not sess.cache.is_swapped
        assert torch.equal(sess.cache.key_cache[0], k0_before), "BAGEL KV swap round-trip mismatch"
        _log("BAGEL", t0, "BAGEL smoke PASS!")

        return {
            "model": "BAGEL-7B-MoT",
            "status": "ok",
            "wall_s": round(time.perf_counter() - t0, 2),
            "peak_reserved_mib": backend.peak_reserved_mib(),
            "vmm_stats": asdict(vmm.stats()),
            "ar1": {"ttft_ms": ar1["ttft_ms"], "n_tpots": len(ar1["tpots_ms"]), "kv_bytes": ar1["kv_bytes"], "text": ar1["text"][:120]},
            "dit": {k: dit[k] for k in ("dit_ms", "h2d_weight_ms", "vae_ms", "cfg_merge_calls", "cfg_shared_attn_calls", "cfg_shared_prefix_len")},
            "image": img_info,
            "ar2": {"ttft_ms": ar2["ttft_ms"], "kv_bytes": ar2["kv_bytes"], "text": ar2["text"][:120]},
            "e3_bi_gemm_calls": int(backend.interceptor.batch_invariant_gemm_calls),
            "kv_swap_roundtrip_bit_exact": True,
        }
    finally:
        backend.close()
        preempt.close()
        vmm.close()
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        except Exception:
            pass


def _smoke_internvlu(model_dir: Path, vendor_dir: Path, out_dir: Path) -> dict[str, Any]:
    import torch

    from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
    from crossfade.models.internvl_u import InternVLUBackend
    from crossfade.runtime.memory import HbmBudgetManager, compute_vmm_max_pool_bytes
    from crossfade.runtime.preempt import PreemptionController
    from crossfade.runtime.vmm import TriPoolVmm
    from eval.exactness import is_degenerate_output

    t0 = time.perf_counter()
    _log("INTERNVLU", t0, f"loading pipeline from {model_dir} (vendor={vendor_dir}) ...")
    cfg = ClusterConfig(
        name="smoke_internvlu",
        num_gpus=1,
        gpus_per_node=1,
        model_family="internvl_u",
        vendor_dir=str(vendor_dir),
        vmm=VmmConfig(
            use_vmm=True,
            use_expert_pager=True,
            use_scoped_vae=True,
            super_pool_mib=6144,
            fine_kv_pool_mib=256,
            super_handle_mib=16,
            allow_overflow=True,
        ),
        preempt=PreemptConfig(mode="layer_chunk"),
    )
    backend = InternVLUBackend(
        rank=0, config=cfg, model_dir=model_dir, vendor_dir=vendor_dir, device_index=0
    )
    assert backend._is_real_pipeline, "expected real InternVLUPipeline"
    assert backend.num_dit_layers() == 20, f"expected 20 InternVL-U DiT blocks, got {backend.num_dit_layers()}"
    _log("INTERNVLU", t0, f"pipeline loaded; free/total GPU = {[round(x/(1024**3), 2) for x in torch.cuda.mem_get_info(0)]} GiB")

    prof = backend.memory_profile()
    vmm = TriPoolVmm(cfg.vmm, device=0, simulated=False, max_pool_bytes=compute_vmm_max_pool_bytes(cfg.vmm, prof))
    budget = HbmBudgetManager(cfg.vmm, prof, vmm=vmm, device_index=0)
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    try:
        backend.bind_runtime(vmm=vmm, budget=budget, preempt=preempt, pacer=None)
        assert backend.pager.expert_id >= 0
        assert backend.resident_alpha() == 1.0
        _log("INTERNVLU", t0, f"runtime bound (expert_id={backend.pager.expert_id}, alpha={backend.resident_alpha()}); running AR + bridge ...")

        ar = backend.run_ar(
            ctx_id="smoke_i0",
            prompt="A quiet wooden tea house beside autumn maple trees.",
            max_tokens=16,
            prepare_for_dit=True,
        )
        _log("INTERNVLU", t0, f"AR done: ttft={ar['ttft_ms']}ms, bridge={ar['bridge_bytes']}B, text={ar['text'][:80]!r}")
        assert ar["status"] == "ok", f"InternVL-U AR failed: {ar}"
        assert ar["text"].strip(), f"InternVL-U AR returned empty text: {ar}"
        assert not is_degenerate_output(ar["text"]), f"InternVL-U AR degenerate text: {ar['text']!r}"
        assert ar["bridge_bytes"] > 100_000, f"InternVL-U bridge too small: {ar['bridge_bytes']}"

        blob, meta = backend.pack_context("smoke_i0", release_after_pack=True)
        backend.unpack_context("smoke_i1", blob, meta)

        img_path = out_dir / "smoke_internvlu.png"
        _log("INTERNVLU", t0, "running 512x512 6-step DiT + Scoped-VAE latents_to_pixels ...")
        dit = backend.run_dit(
            ctx_id="smoke_i1",
            prompt="A quiet wooden tea house beside autumn maple trees.",
            height=512,
            width=512,
            dit_steps=6,
            seed=42,
            save_image_path=str(img_path),
        )
        _log("INTERNVLU", t0, f"DiT done: dit_ms={dit['dit_ms']}, vae_ms={dit['vae_ms']}, vae_scope_calls={budget.vae_scope_calls}")
        assert dit["status"] == "ok", f"InternVL-U DiT failed: {dit}"
        assert budget.vae_scope_calls >= 1, "expected InternVL-U Scoped-VAE Arena-2 call"
        assert img_path.is_file(), f"InternVL-U image missing at {img_path}"
        img_info = _image_stats(img_path)
        assert img_info["std"] > 1.0, f"InternVL-U image appears degenerate: {img_info}"
        _log("INTERNVLU", t0, "InternVL-U smoke PASS!")

        return {
            "model": "InternVL-U",
            "status": "ok",
            "wall_s": round(time.perf_counter() - t0, 2),
            "peak_reserved_mib": backend.peak_reserved_mib(),
            "vmm_stats": asdict(vmm.stats()),
            "ar": {"ttft_ms": ar["ttft_ms"], "n_tpots": len(ar["tpots_ms"]), "bridge_bytes": ar["bridge_bytes"], "text": ar["text"][:120]},
            "dit": {k: dit[k] for k in ("dit_ms", "h2d_weight_ms", "vae_ms")},
            "vae_scope_calls": int(budget.vae_scope_calls),
            "image": img_info,
        }
    finally:
        backend.close()
        preempt.close()
        vmm.close()
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real-weight 1-GPU smoke test for Crossfade v2")
    ap.add_argument("--only", choices=("all", "bagel", "internvl_u"), default="all")
    ap.add_argument("--bagel-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/BAGEL-7B-MoT"))
    ap.add_argument("--internvlu-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/InternVL-U"))
    ap.add_argument("--internvlu-vendor", type=Path, default=Path("/shared/data/MORPHSERVE/vendor/internvlu_pkg"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/crossfade_smoke"))
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--timeout-s", type=int, default=360)
    args = ap.parse_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "1"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("bagel", "internvl_u"):
        faulthandler.dump_traceback_later(90, repeat=True, file=sys.stderr)
        try:
            res = (
                _smoke_bagel(args.bagel_dir, args.out_dir)
                if args.only == "bagel"
                else _smoke_internvlu(args.internvlu_dir, args.internvlu_vendor, args.out_dir)
            )
        finally:
            faulthandler.cancel_dump_traceback_later()
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            args.summary_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return 0

    summary: dict[str, Any] = {}
    for target in ("bagel", "internvl_u"):
        print(f"=== [SMOKE] Launching isolated 1-GPU smoke for {target} (live output) ===", flush=True)
        sub_json = args.out_dir / f"{target}_summary.json"
        sub_json.unlink(missing_ok=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--only",
            target,
            "--bagel-dir",
            str(args.bagel_dir),
            "--internvlu-dir",
            str(args.internvlu_dir),
            "--internvlu-vendor",
            str(args.internvlu_vendor),
            "--out-dir",
            str(args.out_dir),
            "--summary-json",
            str(sub_json),
        ]
        proc = subprocess.run(cmd, check=False, timeout=int(args.timeout_s))
        if proc.returncode != 0:
            raise SystemExit(f"smoke {target} failed with rc={proc.returncode}")
        summary[target] = json.loads(sub_json.read_text(encoding="utf-8"))

    out_json = args.out_dir / "real_models_smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [SMOKE] ALL REAL-WEIGHT 1-GPU SMOKES PASSED ({out_json}) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
