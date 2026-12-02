"""1x1 A100 microbenchmark & bit-exactness verification probe for Innovation 1 (Batch-Invariant Decode GEMM).

Verifies on real A100 CUDA + Triton:
  (a) 100% bit-exact identical output between `B=1` and `B in {2, 4, 8}` (`max_abs_diff == 0.0`,
      `bitwise_exact == True` across every row `i in range(B)`),
  (b) `< 5%` latency tax vs cuBLAS (`torch.nn.functional.linear`) across BAGEL-7B-MoT AR decode
      projection shapes (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, `lm_head`).

Usage (inside Kairos 1x1 A100 container):
  PYTHONPATH=python python3 -m morphserve.bench.probe_innov1_batch_invariant --out /shared/output/morphserve/probe_innov1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from morphserve.kernels.batch_invariant_gemm import (
    batch_invariant_linear,
    has_triton_cuda_backend,
)

# Canonical BAGEL-7B-MoT / Qwen2.5-7B AR decode linear shapes: (name, N, K)
BAGEL_DECODE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("qkv_proj", 4608, 3584),
    ("o_proj", 3584, 3584),
    ("gate_up_proj", 37888, 3584),
    ("down_proj", 3584, 18944),
    ("lm_head", 152064, 3584),
)


def run_probe(
    *,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8),
    dtype_name: str = "bfloat16",
    warmup_iters: int = 20,
    bench_iters: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("probe_innov1_batch_invariant requires a CUDA GPU (run inside 1x1 A100 container)")

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[dtype_name]
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    def _time_cuda_us(fn) -> float:
        for _ in range(warmup_iters):
            fn()
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(bench_iters):
            fn()
        ev1.record()
        torch.cuda.synchronize(device)
        return (ev0.elapsed_time(ev1) * 1000.0) / float(bench_iters)

    max_b = max(batch_sizes)
    results: list[dict[str, Any]] = []
    all_bit_exact = True
    cublas_drifts_detected = 0

    for name, n_dim, k_dim in BAGEL_DECODE_SHAPES:
        x_full = torch.randn((max_b, k_dim), dtype=dtype, device=device)
        w = torch.randn((n_dim, k_dim), dtype=dtype, device=device) * (k_dim**-0.5)
        bias = torch.randn((n_dim,), dtype=dtype, device=device) * 0.01 if name == "qkv_proj" else None

        # Compute reference B=1 outputs row-by-row for BOTH Triton batch-invariant & cuBLAS.
        triton_b1_rows = [batch_invariant_linear(x_full[i : i + 1], w, bias) for i in range(max_b)]
        cublas_b1_rows = [F.linear(x_full[i : i + 1], w, bias) for i in range(max_b)]

        per_b: dict[str, Any] = {}
        for b in batch_sizes:
            xb = x_full[:b]
            y_triton = batch_invariant_linear(xb, w, bias)
            y_cublas = F.linear(xb, w, bias)

            ref_t = torch.cat(triton_b1_rows[:b], dim=0)
            ref_c = torch.cat(cublas_b1_rows[:b], dim=0)

            triton_max_diff = float((y_triton.float() - ref_t.float()).abs().max().item())
            triton_exact = bool(torch.equal(y_triton, ref_t))
            cublas_max_diff = float((y_cublas.float() - ref_c.float()).abs().max().item())
            cublas_exact = bool(torch.equal(y_cublas, ref_c))
            if not triton_exact:
                all_bit_exact = False
            if b > 1 and not cublas_exact:
                cublas_drifts_detected += 1

            # Also verify closeness vs cuBLAS baseline (numerical accuracy, not bit-identity).
            vs_cublas_diff = float((y_triton.float() - y_cublas.float()).abs().max().item())

            t_triton_us = _time_cuda_us(lambda: batch_invariant_linear(xb, w, bias))
            t_cublas_us = _time_cuda_us(lambda: F.linear(xb, w, bias))
            tax_pct = ((t_triton_us / max(1e-6, t_cublas_us)) - 1.0) * 100.0

            per_b[f"B={b}"] = {
                "triton_b1_max_abs_diff": triton_max_diff,
                "triton_b1_bit_exact": triton_exact,
                "cublas_b1_max_abs_diff": cublas_max_diff,
                "cublas_b1_bit_exact": cublas_exact,
                "triton_vs_cublas_max_abs_diff": round(vs_cublas_diff, 6),
                "triton_us": round(t_triton_us, 2),
                "cublas_us": round(t_cublas_us, 2),
                "latency_tax_pct": round(tax_pct, 2),
            }

        results.append({"layer": name, "N": n_dim, "K": k_dim, "has_bias": bias is not None, "batches": per_b})

    # Compute full 28-layer + lm_head decode step total latency tax per B.
    step_summary: dict[str, Any] = {}
    for b in batch_sizes:
        bk = f"B={b}"
        triton_step_us = 0.0
        cublas_step_us = 0.0
        for r in results:
            mult = 1 if r["layer"] == "lm_head" else 28
            triton_step_us += mult * float(r["batches"][bk]["triton_us"])
            cublas_step_us += mult * float(r["batches"][bk]["cublas_us"])
        step_summary[bk] = {
            "triton_step_ms": round(triton_step_us / 1000.0, 3),
            "cublas_step_ms": round(cublas_step_us / 1000.0, 3),
            "step_latency_tax_pct": round(((triton_step_us / max(1e-6, cublas_step_us)) - 1.0) * 100.0, 2),
        }

    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "triton_cuda_backend": has_triton_cuda_backend(),
        "dtype": dtype_name,
        "all_b1_to_b8_bit_exact": all_bit_exact,
        "cublas_batch_drifts_detected": cublas_drifts_detected,
        "step_28layer_summary": step_summary,
        "layers": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe Innovation 1 decode-only batch-invariant Triton GEMM")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    rep = run_probe(dtype_name=args.dtype, warmup_iters=args.warmup, bench_iters=args.iters)
    txt = json.dumps(rep, indent=2)
    print(txt)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
