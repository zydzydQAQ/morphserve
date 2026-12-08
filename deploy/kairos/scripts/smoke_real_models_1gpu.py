#!/usr/bin/env python3
"""Real-weight 1-GPU A100 smoke verification for BAGEL-7B-MoT and InternVL-U on Crossfade v2.

Runs each model in an isolated subprocess so VRAM is cleanly released between models.
Verifies real weight loading, TriPool-VMM Arena 1/2/3 operation, E1 FlashPrefix-CFG,
E2 GPU loopback, E3 batch-invariant decode, real AR TTFT/TPOT, real DiT generation,
real Scoped-VAE decoding, and non-degenerate text & image outputs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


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

    backend.prepare_for_vmm_init()
    prof = backend.memory_profile()
    vmm = TriPoolVmm(cfg.vmm, device=0, simulated=False, max_pool_bytes=compute_vmm_max_pool_bytes(cfg.vmm, prof))
    budget = HbmBudgetManager(cfg.vmm, prof, vmm=vmm, device_index=0)
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    try:
        backend.bind_runtime(vmm=vmm, budget=budget, preempt=preempt, pacer=None)
        assert backend.pager.expert_id >= 0
        assert backend.resident_alpha() == 1.0

        # Turn 1: Real AR decode with E3 batch-invariant decode enabled (prompt > 32 tokens so Turn 2 hits E1 CFG sharing).
        ar1 = backend.run_ar(
            ctx_id="smoke_b0",
            prompt=(
                "You are a concise physics assistant helping design an educational science illustration. "
                "Explain clearly in one short sentence why solid ice floats on top of liquid water in winter lakes."
            ),
            max_tokens=20,
        )
        assert ar1["status"] == "ok", f"BAGEL AR1 failed: {ar1}"
        assert ar1["text"].strip(), f"BAGEL AR1 returned empty text: {ar1}"
        assert not is_degenerate_output(ar1["text"]), f"BAGEL AR1 degenerate text: {ar1['text']!r}"
        assert ar1["kv_bytes"] > 4096, f"BAGEL AR1 KV bytes too small: {ar1['kv_bytes']}"
        assert backend.interceptor is not None and backend.interceptor.batch_invariant_gemm_calls > 0

        # Turn 2: Real 512x512 DiT generation with E1 FlashPrefix-CFG + E2 GPU loopback + Arena-3 pager.
        img_path = out_dir / "smoke_bagel.png"
        dit = backend.run_dit(
            ctx_id="smoke_b0",
            prompt="A calm Japanese rock garden with red maple leaves in morning sunlight.",
            height=512,
            width=512,
            dit_steps=6,
            seed=42,
            save_image_path=str(img_path),
        )
        assert dit["status"] == "ok", f"BAGEL DiT failed: {dit}"
        assert img_path.is_file(), f"BAGEL image missing at {img_path}"
        img_info = _image_stats(img_path)
        assert img_info["std"] > 1.0, f"BAGEL image appears degenerate: {img_info}"
        assert dit["cfg_merge_calls"] > 0 and dit["cfg_shared_attn_calls"] > 0, f"E1 CFG hooks did not fire: {dit}"

        sess = backend._get_session("smoke_b0")
        assert sess.last_u8_image is not None and torch.is_tensor(sess.last_u8_image)
        assert tuple(sess.last_u8_image.shape) == (3, 512, 512) and sess.last_u8_image.dtype == torch.uint8

        # Turn 3: Real follow-up AR turn consuming E2 GPU uint8 loopback image.
        ar2 = backend.run_ar(
            ctx_id="smoke_b0",
            prompt="Describe the main elements shown in this image in one short sentence.",
            use_prev_image=True,
            max_tokens=16,
        )
        assert ar2["status"] == "ok" and ar2["text"].strip(), f"BAGEL AR2 loopback failed: {ar2}"
        assert not is_degenerate_output(ar2["text"]), f"BAGEL AR2 degenerate text: {ar2['text']!r}"
        assert ar2["kv_bytes"] > ar1["kv_bytes"], "expected KV growth after E2 image loopback"

        # Arena-1 KV host swap-out & bit-exact restore check on real BAGEL KV cache.
        k0_before = sess.cache.key_cache[0].clone()
        backend.mark_thinking("smoke_b0")
        assert sess.cache.is_swapped
        res_bytes = backend.ensure_ctx_resident("smoke_b0")
        assert res_bytes > 0 and not sess.cache.is_swapped
        assert torch.equal(sess.cache.key_cache[0], k0_before), "BAGEL KV swap round-trip mismatch"

        return {
            "model": "BAGEL-7B-MoT",
            "status": "ok",
            "wall_s": round(time.perf_counter() - t0, 2),
            "peak_reserved_mib": backend.peak_reserved_mib(),
            "vmm_stats": vmm.stats(),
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


def _smoke_internvlu(model_dir: Path, vendor_dir: Path, out_dir: Path) -> dict[str, Any]:
    from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
    from crossfade.models.internvl_u import InternVLUBackend
    from crossfade.runtime.memory import HbmBudgetManager, compute_vmm_max_pool_bytes
    from crossfade.runtime.preempt import PreemptionController
    from crossfade.runtime.vmm import TriPoolVmm
    from eval.exactness import is_degenerate_output

    t0 = time.perf_counter()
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

    prof = backend.memory_profile()
    vmm = TriPoolVmm(cfg.vmm, device=0, simulated=False, max_pool_bytes=compute_vmm_max_pool_bytes(cfg.vmm, prof))
    budget = HbmBudgetManager(cfg.vmm, prof, vmm=vmm, device_index=0)
    preempt = PreemptionController(cfg.preempt, num_layers=backend.num_dit_layers())
    try:
        backend.bind_runtime(vmm=vmm, budget=budget, preempt=preempt, pacer=None)
        assert backend.pager.expert_id >= 0
        assert backend.resident_alpha() == 1.0

        # Turn 1: Real InternVL-U AR + real ~0.44 MiB bridge preparation.
        ar = backend.run_ar(
            ctx_id="smoke_i0",
            prompt="A quiet wooden tea house beside autumn maple trees.",
            max_tokens=16,
            prepare_for_dit=True,
        )
        assert ar["status"] == "ok", f"InternVL-U AR failed: {ar}"
        assert ar["text"].strip(), f"InternVL-U AR returned empty text: {ar}"
        assert not is_degenerate_output(ar["text"]), f"InternVL-U AR degenerate text: {ar['text']!r}"
        assert ar["bridge_bytes"] > 100_000, f"InternVL-U bridge too small: {ar['bridge_bytes']}"

        # Pack & unpack bridge state to verify cross-rank transfer integrity.
        blob, meta = backend.pack_context("smoke_i0", release_after_pack=True)
        backend.unpack_context("smoke_i1", blob, meta)

        # Turn 2: Real 512x512 DiT generation + real Arena-2 Scoped-VAE `latents_to_pixels` decode.
        img_path = out_dir / "smoke_internvlu.png"
        dit = backend.run_dit(
            ctx_id="smoke_i1",
            prompt="A quiet wooden tea house beside autumn maple trees.",
            height=512,
            width=512,
            dit_steps=6,
            seed=42,
            save_image_path=str(img_path),
        )
        assert dit["status"] == "ok", f"InternVL-U DiT failed: {dit}"
        assert budget.vae_scope_calls >= 1, "expected InternVL-U Scoped-VAE Arena-2 call"
        assert img_path.is_file(), f"InternVL-U image missing at {img_path}"
        img_info = _image_stats(img_path)
        assert img_info["std"] > 1.0, f"InternVL-U image appears degenerate: {img_info}"

        return {
            "model": "InternVL-U",
            "status": "ok",
            "wall_s": round(time.perf_counter() - t0, 2),
            "peak_reserved_mib": backend.peak_reserved_mib(),
            "vmm_stats": vmm.stats(),
            "ar": {"ttft_ms": ar["ttft_ms"], "n_tpots": len(ar["tpots_ms"]), "bridge_bytes": ar["bridge_bytes"], "text": ar["text"][:120]},
            "dit": {k: dit[k] for k in ("dit_ms", "h2d_weight_ms", "vae_ms")},
            "vae_scope_calls": int(budget.vae_scope_calls),
            "image": img_info,
        }
    finally:
        backend.close()
        preempt.close()
        vmm.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real-weight 1-GPU smoke test for Crossfade v2")
    ap.add_argument("--only", choices=("all", "bagel", "internvl_u"), default="all")
    ap.add_argument("--bagel-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/BAGEL-7B-MoT"))
    ap.add_argument("--internvlu-dir", type=Path, default=Path("/shared/data/MORPHSERVE/models/InternVL-U"))
    ap.add_argument("--internvlu-vendor", type=Path, default=Path("/shared/data/MORPHSERVE/vendor/internvlu_pkg"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/crossfade_smoke"))
    args = ap.parse_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "1"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only == "bagel":
        res = _smoke_bagel(args.bagel_dir, args.out_dir)
        print(json.dumps(res, indent=2), flush=True)
        return 0
    if args.only == "internvl_u":
        res = _smoke_internvlu(args.internvlu_dir, args.internvlu_vendor, args.out_dir)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    summary: dict[str, Any] = {}
    for target in ("bagel", "internvl_u"):
        print(f"=== [SMOKE] Launching isolated 1-GPU smoke for {target} ===", flush=True)
        cmd = [
            sys.executable,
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
        ]
        proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
        if proc.stdout:
            print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, flush=True)
        if proc.returncode != 0:
            raise SystemExit(f"smoke {target} failed with rc={proc.returncode}")
        # Parse trailing JSON object from stdout.
        brace = proc.stdout.rfind("\n{")
        blob = proc.stdout[brace + 1 :] if brace >= 0 else proc.stdout.strip()
        summary[target] = json.loads(blob)

    out_json = args.out_dir / "real_models_smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [SMOKE] ALL REAL-WEIGHT 1-GPU SMOKES PASSED ({out_json}) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
