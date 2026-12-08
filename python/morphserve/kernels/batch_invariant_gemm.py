"""Innovation 1: Decode-Only Batch-Invariant Triton GEMM (`Bit-Exact B > 1`).

Why standard cuBLAS breaks `B=1` vs `B>1` bit-exactness:
  cuBLAS dispatches different tile shapes (`BLOCK_M`, `BLOCK_K`) and `SPLIT_K` reduction
  trees depending on batch size `M = B`, introducing 1-2 ULP BF16/FP16 drift that can flip
  greedy argmax tokens and propagate into subsequent multi-turn KV / DiT ODE steps.

How this module guarantees mathematically identical `B=1..16` AR decode outputs (`max_abs_diff == 0.0`):
  - Fixed `BLOCK_M = 16` (masked for rows `m >= M`), fixed `BLOCK_K = 64`, fixed `BLOCK_N`
    chosen solely from `(N, K)` — **NEVER** from `M`!
  - **Zero split-K**: strict ascending sequential K-tile accumulation into FP32 `acc`
    followed by a single final cast to `x.dtype`.
  - Every valid row `i < M` executes the exact same Tensor Core / FMA reduction tree
    whether `B = 1, 2, 4, 8, or 16`.
  - Scoped strictly to memory-bandwidth-bound AR decode (`1 <= M <= 16`); compute-bound
    Prefill and DiT stay on cuBLAS with zero overhead.
"""

from __future__ import annotations

import os
from typing import Any

MAX_BATCH_INVARIANT_M = 16
FIXED_BLOCK_M = 16
FIXED_BLOCK_K = 64

try:
    import torch as _TORCH
except ImportError:  # pragma: no cover
    _TORCH = None  # type: ignore[assignment]

try:
    import numpy as _NP
except ImportError:  # pragma: no cover
    _NP = None  # type: ignore[assignment]

try:
    import triton as _TRITON
    import triton.language as _TL

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _TRITON = None  # type: ignore[assignment]
    _TL = None  # type: ignore[assignment]
    _HAS_TRITON = False


def has_triton_cuda_backend() -> bool:
    """True when both Triton and a live CUDA device are available."""
    return bool(_HAS_TRITON and _TORCH is not None and _TORCH.cuda.is_available())


def select_fixed_block_n(n_dim: int) -> int:
    """Choose `BLOCK_N` strictly from `N` (NEVER from `M=B`) to saturate A100 108 SMs."""
    return 32 if int(n_dim) <= 8192 else 64


if _HAS_TRITON:

    @_TRITON.jit
    def _batch_invariant_decode_linear_kernel(
        x_ptr,
        w_ptr,
        bias_ptr,
        y_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ym,
        stride_yn,
        HAS_BIAS: _TL.constexpr,
        USE_IEEE_FP32: _TL.constexpr,
        BLOCK_M: _TL.constexpr,
        BLOCK_N: _TL.constexpr,
        BLOCK_K: _TL.constexpr,
    ):
        """Fixed-tile, zero-split-K weight-streaming GEMM: `Y[M, N] = X[M, K] @ W[N, K].T + bias`."""
        pid_n = _TL.program_id(axis=0)
        pid_m = _TL.program_id(axis=1)

        offs_m = pid_m * BLOCK_M + _TL.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + _TL.arange(0, BLOCK_N)
        offs_k = _TL.arange(0, BLOCK_K)

        m_mask = offs_m < M
        n_mask = offs_n < N

        offs_m64 = offs_m.to(_TL.int64)
        offs_n64 = offs_n.to(_TL.int64)
        offs_k64 = offs_k.to(_TL.int64)

        acc = _TL.zeros((BLOCK_M, BLOCK_N), dtype=_TL.float32)

        x_ptrs = x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk
        w_ptrs = w_ptr + offs_k64[:, None] * stride_wk + offs_n64[None, :] * stride_wn

        # Strict ascending sequential K-tile loop (zero split-K -> batch-invariant reduction tree).
        num_k_tiles = _TL.cdiv(K, BLOCK_K)
        for kt in range(0, num_k_tiles):
            k_start = kt * BLOCK_K
            k_mask = (k_start + offs_k) < K
            a = _TL.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = _TL.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if USE_IEEE_FP32:
                acc = _TL.dot(a, b, acc, input_precision="ieee")
            else:
                acc = _TL.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk

        if HAS_BIAS:
            bias = _TL.load(bias_ptr + offs_n64, mask=n_mask, other=0.0).to(_TL.float32)
            acc = acc + bias[None, :]

        out = acc.to(y_ptr.dtype.element_ty)
        y_ptrs = y_ptr + offs_m64[:, None] * stride_ym + offs_n64[None, :] * stride_yn
        _TL.store(y_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])

    @_TRITON.jit
    def _batch_invariant_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        stride_ym,
        D,
        eps,
        BLOCK_D: _TL.constexpr,
    ):
        """Single-CTA per-row fixed-BLOCK_D RMSNorm (`B=1..16` bit-identical reduction tree)."""
        row = _TL.program_id(axis=0).to(_TL.int64)
        offs_d = _TL.arange(0, BLOCK_D)
        d_mask = offs_d < D
        x_row = _TL.load(x_ptr + row * stride_xm + offs_d, mask=d_mask, other=0.0).to(_TL.float32)
        w_row = _TL.load(w_ptr + offs_d, mask=d_mask, other=0.0).to(_TL.float32)
        var = _TL.sum(x_row * x_row, axis=0) / _TL.full((), D, dtype=_TL.float32)
        inv_rms = _TL.rsqrt(var + eps)
        y_row = (x_row * inv_rms * w_row).to(y_ptr.dtype.element_ty)
        _TL.store(y_ptr + row * stride_ym + offs_d, y_row, mask=d_mask)


def batch_invariant_linear_ref(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    block_k: int = FIXED_BLOCK_K,
) -> Any:
    """Deterministic fixed-K-tile FP32-accumulated reference linear op (PyTorch or NumPy).

    Produces bit-identical row outputs for any batch size `M >= 1` because every row
    accumulates over identical fixed `block_k` chunks in strict ascending `k` order.
    """
    bk = max(1, int(block_k))
    if _TORCH is not None and _TORCH.is_tensor(x):
        orig_shape = tuple(int(d) for d in x.shape)
        k_dim = orig_shape[-1]
        n_dim = int(weight.shape[0])
        x_2d = x.reshape(-1, k_dim)
        m_dim = int(x_2d.shape[0])
        acc = _TORCH.zeros((m_dim, n_dim), dtype=_TORCH.float32, device=x.device)
        for k0 in range(0, k_dim, bk):
            k1 = min(k_dim, k0 + bk)
            # Per-row inner product over the fixed K-tile in FP32 (independent of batch size M).
            xk = x_2d[:, k0:k1].to(_TORCH.float32)  # [M, bk]
            wk = weight[:, k0:k1].to(_TORCH.float32)  # [N, bk]
            # Elementwise multiply + fixed-order sum over k guarantees zero BLAS M-dispatch drift!
            prod = xk[:, None, :] * wk[None, :, :]  # [M, N, bk]
            tile_sum = _TORCH.zeros((m_dim, n_dim), dtype=_TORCH.float32, device=x.device)
            for j in range(k1 - k0):
                tile_sum = tile_sum + prod[:, :, j]
            acc = acc + tile_sum
        if bias is not None:
            acc = acc + bias.to(_TORCH.float32).unsqueeze(0)
        return acc.to(x.dtype).reshape(*orig_shape[:-1], n_dim)

    if _NP is not None:
        x_arr = _NP.asarray(x)
        w_arr = _NP.asarray(weight)
        orig_dtype = x_arr.dtype
        orig_shape = x_arr.shape
        k_dim = int(orig_shape[-1])
        n_dim = int(w_arr.shape[0])
        x_2d = x_arr.reshape(-1, k_dim)
        m_dim = int(x_2d.shape[0])
        acc = _NP.zeros((m_dim, n_dim), dtype=_NP.float32)
        for k0 in range(0, k_dim, bk):
            k1 = min(k_dim, k0 + bk)
            xk = x_2d[:, k0:k1].astype(_NP.float32, copy=False)
            wk = w_arr[:, k0:k1].astype(_NP.float32, copy=False)
            prod = xk[:, None, :] * wk[None, :, :]
            tile_sum = _NP.zeros((m_dim, n_dim), dtype=_NP.float32)
            for j in range(k1 - k0):
                tile_sum = tile_sum + prod[:, :, j]
            acc = acc + tile_sum
        if bias is not None:
            acc = acc + _NP.asarray(bias, dtype=_NP.float32)[None, :]
        return acc.astype(orig_dtype, copy=False).reshape(*orig_shape[:-1], n_dim)

    raise RuntimeError("Neither torch nor numpy is available for batch_invariant_linear_ref")


def batch_invariant_linear(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    max_batch_m: int = MAX_BATCH_INVARIANT_M,
    force_reference: bool = False,
) -> Any:
    """Decode-only batch-invariant linear projection `Y = X @ W.T + bias`.

    - On CUDA with Triton installed and `1 <= M <= max_batch_m` (default 16) with BF16/FP16/FP32
      inputs, launches the fixed-reduction-tree Triton kernel (`BLOCK_M=16, BLOCK_K=64, split-K=1`).
    - On CPU or when Triton is unavailable (or `force_reference=True`), falls back to
      `batch_invariant_linear_ref` (guaranteed identical row outputs across `B=1..16`).
    - For `M > max_batch_m` (compute-bound Prefill / DiT), delegates to standard `F.linear`
      so compute-bound phases incur zero latency overhead.
    """
    if _TORCH is not None and _TORCH.is_tensor(x):
        orig_shape = tuple(int(d) for d in x.shape)
        if len(orig_shape) < 1:
            raise ValueError(f"expected >=1D input tensor, got shape {orig_shape}")
        k_dim = orig_shape[-1]
        x_2d = x.reshape(-1, k_dim)
        m_dim = int(x_2d.shape[0])
        n_dim = int(weight.shape[0])
        if int(weight.shape[1]) != k_dim:
            raise ValueError(f"weight shape {tuple(weight.shape)} incompatible with input K={k_dim}")
        if m_dim == 0:
            return _TORCH.empty((*orig_shape[:-1], n_dim), dtype=x.dtype, device=x.device)
        if m_dim > int(max_batch_m) and not force_reference:
            import torch.nn.functional as F

            return F.linear(x, weight, bias)
        if (
            not force_reference
            and _HAS_TRITON
            and x_2d.is_cuda
            and weight.is_cuda
            and (bias is None or bias.is_cuda)
            and x_2d.dtype in (_TORCH.bfloat16, _TORCH.float16, _TORCH.float32)
            and weight.dtype == x_2d.dtype
        ):
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            w_2d = weight if weight.is_contiguous() else weight.contiguous()
            has_bias = bias is not None
            b_1d = bias.contiguous() if (has_bias and not bias.is_contiguous()) else bias
            y_2d = _TORCH.empty((m_dim, n_dim), dtype=x_2d.dtype, device=x_2d.device)
            block_n = select_fixed_block_n(n_dim)
            grid = (_TRITON.cdiv(n_dim, block_n), _TRITON.cdiv(m_dim, FIXED_BLOCK_M))
            use_ieee_fp32 = x_2d.dtype == _TORCH.float32
            _batch_invariant_decode_linear_kernel[grid](
                x_2d,
                w_2d,
                b_1d if has_bias else y_2d,
                y_2d,
                m_dim,
                n_dim,
                k_dim,
                x_2d.stride(0),
                x_2d.stride(1),
                w_2d.stride(0),
                w_2d.stride(1),
                y_2d.stride(0),
                y_2d.stride(1),
                HAS_BIAS=has_bias,
                USE_IEEE_FP32=use_ieee_fp32,
                BLOCK_M=FIXED_BLOCK_M,
                BLOCK_N=block_n,
                BLOCK_K=FIXED_BLOCK_K,
                num_warps=4,
                num_stages=3,
            )
            return y_2d.reshape(*orig_shape[:-1], n_dim)
        return batch_invariant_linear_ref(x, weight, bias)

    if _NP is not None:
        x_arr = _NP.asarray(x)
        w_arr = _NP.asarray(weight)
        if x_arr.ndim < 1:
            raise ValueError(f"expected >=1D input array, got shape {x_arr.shape}")
        if w_arr.ndim != 2 or int(w_arr.shape[1]) != int(x_arr.shape[-1]):
            raise ValueError(f"weight shape {w_arr.shape} incompatible with input K={x_arr.shape[-1]}")
        x_2d = x_arr.reshape(-1, int(x_arr.shape[-1]))
        m_dim = int(x_2d.shape[0])
        if m_dim == 0:
            return _NP.empty((*x_arr.shape[:-1], int(w_arr.shape[0])), dtype=x_arr.dtype)
        if m_dim > int(max_batch_m) and not force_reference:
            out_2d = x_2d.astype(_NP.float32) @ w_arr.astype(_NP.float32).T
            if bias is not None:
                out_2d = out_2d + _NP.asarray(bias, dtype=_NP.float32)[None, :]
            return out_2d.astype(x_arr.dtype).reshape(*x_arr.shape[:-1], int(w_arr.shape[0]))

    return batch_invariant_linear_ref(x, weight, bias)


def extract_linear_weight_bias(mod: Any) -> tuple[Any, Any | None] | None:
    """Safely extract `(weight_2d, bias_1d_or_None)` from `nn.Linear` or vLLM unquantized linear wrappers.

    Returns `None` for quantized/custom wrappers without plain 2D floating-point weights so callers
    can fall back transparently to `mod(x)`.
    """
    if mod is None:
        return None
    # Reject quantized vLLM layers cleanly so we never bypass quantization dequant/GEMM logic.
    if getattr(mod, "quant_method", None) is not None:
        qm_name = type(mod.quant_method).__name__.lower()
        if "unquantized" not in qm_name:
            return None
    # Unwrap common wrapper attributes (e.g. MoT dual-expert linear exposing `.und_proj` / `.linear`).
    cand = mod
    for attr in ("und_proj", "linear"):
        sub = getattr(cand, attr, None)
        if sub is not None and hasattr(sub, "weight"):
            cand = sub
            break
    w = getattr(cand, "weight", None)
    if w is None:
        return None
    shape = getattr(w, "shape", None)
    if shape is None or len(shape) != 2:
        return None
    if _TORCH is not None and _TORCH.is_tensor(w):
        if w.dtype not in (_TORCH.bfloat16, _TORCH.float16, _TORCH.float32):
            return None
    b = getattr(cand, "bias", None)
    if b is not None and getattr(b, "numel", lambda: 1)() == 0:
        b = None
    return w, b


def apply_batch_invariant_linear(
    mod: Any,
    x: Any,
    *,
    return_tuple: bool = False,
    max_batch_m: int = MAX_BATCH_INVARIANT_M,
) -> Any:
    """Run `mod(x)` through `batch_invariant_linear` when `mod` exposes a plain 2D weight matrix.

    For vLLM linear wrappers that return `(out, bias_out)`, set `return_tuple=True` to match signature.
    """
    # Only apply to unsharded (TP=1) linear layers; TP>1 requires all-reduce handled by `mod(x)`.
    if int(getattr(mod, "tp_size", 1) or 1) > 1:
        return mod(x)
    wb = extract_linear_weight_bias(mod)
    if wb is None:
        return mod(x)
    w, b = wb
    # Respect vLLM `skip_bias_add` if present.
    skip_bias = bool(getattr(mod, "skip_bias_add", False))
    eff_bias = None if skip_bias else b
    if _TORCH is not None and _TORCH.is_tensor(x) and _TORCH.is_tensor(w):
        if x.dtype != w.dtype:
            x = x.to(w.dtype)
    out = batch_invariant_linear(x, w, eff_bias, max_batch_m=max_batch_m)
    if return_tuple:
        return out, (b if skip_bias else None)
    return out


def _add_returned_bias(out: Any, bias: Any | None) -> Any:
    if bias is None:
        return out
    if _TORCH is not None and _TORCH.is_tensor(out) and _TORCH.is_tensor(bias) and bias.dtype != out.dtype:
        return out + bias.to(dtype=out.dtype)
    return out + bias


def apply_batch_invariant_mlp(mlp_mod: Any, x: Any, *, max_batch_m: int = MAX_BATCH_INVARIANT_M) -> Any:
    """Execute a Qwen2/BAGEL SwiGLU MLP using batch-invariant decode GEMMs for all projections."""
    # Pattern A (vLLM Qwen2MLP): `gate_up_proj` -> `act_fn` (`SiluAndMul`) -> `down_proj`.
    gate_up = getattr(mlp_mod, "gate_up_proj", None)
    down = getattr(mlp_mod, "down_proj", None)
    act_fn = getattr(mlp_mod, "act_fn", None)
    if (
        gate_up is not None
        and down is not None
        and callable(act_fn)
        and int(getattr(gate_up, "tp_size", 1) or 1) == 1
        and int(getattr(down, "tp_size", 1) or 1) == 1
        and extract_linear_weight_bias(gate_up) is not None
        and extract_linear_weight_bias(down) is not None
    ):
        gu_res = apply_batch_invariant_linear(gate_up, x, return_tuple=True, max_batch_m=max_batch_m)
        gu_out = _add_returned_bias(gu_res[0], gu_res[1]) if isinstance(gu_res, tuple) else gu_res
        act = act_fn(gu_out)
        down_res = apply_batch_invariant_linear(down, act, return_tuple=True, max_batch_m=max_batch_m)
        return _add_returned_bias(down_res[0], down_res[1]) if isinstance(down_res, tuple) else down_res

    # Pattern B (HF Qwen2MLP): `gate_proj`, `up_proj`, `act_fn`, `down_proj`.
    gate = getattr(mlp_mod, "gate_proj", None)
    up = getattr(mlp_mod, "up_proj", None)
    if (
        gate is not None
        and up is not None
        and down is not None
        and callable(act_fn)
        and int(getattr(gate, "tp_size", 1) or 1) == 1
        and int(getattr(up, "tp_size", 1) or 1) == 1
        and int(getattr(down, "tp_size", 1) or 1) == 1
        and extract_linear_weight_bias(gate) is not None
        and extract_linear_weight_bias(up) is not None
        and extract_linear_weight_bias(down) is not None
    ):
        g_res = apply_batch_invariant_linear(gate, x, return_tuple=True, max_batch_m=max_batch_m)
        g_out = _add_returned_bias(g_res[0], g_res[1]) if isinstance(g_res, tuple) else g_res
        u_res = apply_batch_invariant_linear(up, x, return_tuple=True, max_batch_m=max_batch_m)
        u_out = _add_returned_bias(u_res[0], u_res[1]) if isinstance(u_res, tuple) else u_res
        d_res = apply_batch_invariant_linear(down, act_fn(g_out) * u_out, return_tuple=True, max_batch_m=max_batch_m)
        return _add_returned_bias(d_res[0], d_res[1]) if isinstance(d_res, tuple) else d_res

    return mlp_mod(x)


def batch_invariant_rmsnorm(
    x: Any,
    weight: Any,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> Any:
    """Row-independent RMSNorm whose reduction tree depends ONLY on `D` (NEVER on batch size `M`)."""
    if _TORCH is not None and _TORCH.is_tensor(x):
        orig_shape = tuple(int(d) for d in x.shape)
        d_dim = int(orig_shape[-1])
        x_2d = x.reshape(-1, d_dim).contiguous()
        m_dim = int(x_2d.shape[0])
        if m_dim == 0:
            return _TORCH.empty_like(x)
        w_1d = weight.reshape(-1).contiguous()
        if (
            not force_reference
            and _HAS_TRITON
            and x_2d.is_cuda
            and w_1d.is_cuda
            and 1 <= d_dim <= 16384
            and x_2d.dtype in (_TORCH.bfloat16, _TORCH.float16, _TORCH.float32)
        ):
            block_d = 1 << (d_dim - 1).bit_length()
            if block_d < 64:
                block_d = 64
            y_2d = _TORCH.empty_like(x_2d)
            _batch_invariant_rmsnorm_kernel[(m_dim,)](
                x_2d,
                w_1d,
                y_2d,
                x_2d.stride(0),
                y_2d.stride(0),
                d_dim,
                float(eps),
                BLOCK_D=block_d,
                num_warps=4 if block_d <= 4096 else 8,
            )
            return y_2d.reshape(orig_shape)
        # Deterministic per-row FP32 reference fallback
        out_rows = []
        w_f = w_1d.to(_TORCH.float32)
        for i in range(m_dim):
            rf = x_2d[i].to(_TORCH.float32)
            inv = _TORCH.rsqrt((rf * rf).mean() + float(eps))
            out_rows.append((rf * inv * w_f).to(x_2d.dtype))
        return _TORCH.stack(out_rows, dim=0).reshape(orig_shape)

    if _NP is not None:
        x_arr = _NP.asarray(x)
        w_arr = _NP.asarray(weight, dtype=_NP.float32).reshape(-1)
        x_2d = x_arr.reshape(-1, int(x_arr.shape[-1]))
        out = _NP.empty_like(x_2d, dtype=_NP.float32)
        for i in range(x_2d.shape[0]):
            rf = x_2d[i].astype(_NP.float32)
            out[i] = rf * (1.0 / _NP.sqrt(_NP.mean(rf * rf) + float(eps))) * w_arr
        return out.astype(x_arr.dtype).reshape(x_arr.shape)
    raise RuntimeError("Neither torch nor numpy available for batch_invariant_rmsnorm")


def extract_rmsnorm_weight_eps(mod: Any) -> tuple[Any, float] | None:
    if mod is None:
        return None
    w = getattr(mod, "weight", None)
    if w is None or getattr(w, "ndim", 0) != 1:
        return None
    eps_raw = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
    eps = 1e-6 if eps_raw is None else float(eps_raw)
    return w, eps


def apply_batch_invariant_rmsnorm(norm_mod: Any, x: Any) -> Any:
    """Execute an RMSNorm module through `batch_invariant_rmsnorm` when plain 1D weight + eps exist."""
    we = extract_rmsnorm_weight_eps(norm_mod)
    if we is None:
        return norm_mod(x)
    w, eps = we
    if _TORCH is not None and _TORCH.is_tensor(x) and _TORCH.is_tensor(w):
        if int(x.shape[-1]) != int(w.shape[0]):
            return norm_mod(x)
    return batch_invariant_rmsnorm(x, w, eps=eps)


def env_batch_invariant_decode_enabled() -> bool:
    return os.environ.get("MORPHSERVE_BATCH_INVARIANT_DECODE", "0").strip().lower() in ("1", "true", "yes")


__all__ = [
    "FIXED_BLOCK_K",
    "FIXED_BLOCK_M",
    "MAX_BATCH_INVARIANT_M",
    "apply_batch_invariant_linear",
    "apply_batch_invariant_mlp",
    "apply_batch_invariant_rmsnorm",
    "batch_invariant_linear",
    "batch_invariant_linear_ref",
    "batch_invariant_rmsnorm",
    "env_batch_invariant_decode_enabled",
    "extract_linear_weight_bias",
    "extract_rmsnorm_weight_eps",
    "has_triton_cuda_backend",
    "select_fixed_block_n",
]
