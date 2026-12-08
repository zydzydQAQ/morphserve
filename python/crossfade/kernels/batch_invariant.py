"""E3: Decode-only Batch-Invariant Triton GEMM, Single-CTA RMSNorm, and Per-Row SDPA (`B=1..16` bit-exact)."""

from __future__ import annotations

from typing import Any

MAX_BATCH_INVARIANT_M = 16
FIXED_BLOCK_M = 16
FIXED_BLOCK_K = 64

try:
    import torch as _TORCH
except ImportError:  # pragma: no cover
    _TORCH = None  # type: ignore[assignment]

try:
    import triton as _TRITON
    import triton.language as _TL

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _TRITON = None  # type: ignore[assignment]
    _TL = None  # type: ignore[assignment]
    _HAS_TRITON = False


def has_triton_cuda_backend() -> bool:
    return bool(_HAS_TRITON and _TORCH is not None and _TORCH.cuda.is_available())


def select_fixed_block_n(n_dim: int) -> int:
    """Choose `BLOCK_N` strictly from `N` (never from batch size `M`)."""
    return 32 if int(n_dim) <= 8192 else 64


if _HAS_TRITON:

    @_TRITON.jit
    def _decode_linear_kernel(
        x_ptr, w_ptr, bias_ptr, y_ptr, M, N, K,
        stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn,
        HAS_BIAS: _TL.constexpr, USE_IEEE_FP32: _TL.constexpr,
        BLOCK_M: _TL.constexpr, BLOCK_N: _TL.constexpr, BLOCK_K: _TL.constexpr,
    ):
        pid_n = _TL.program_id(axis=0)
        pid_m = _TL.program_id(axis=1)
        offs_m = pid_m * BLOCK_M + _TL.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + _TL.arange(0, BLOCK_N)
        offs_k = _TL.arange(0, BLOCK_K)
        m_mask, n_mask = offs_m < M, offs_n < N
        acc = _TL.zeros((BLOCK_M, BLOCK_N), dtype=_TL.float32)
        x_ptrs = x_ptr + offs_m.to(_TL.int64)[:, None] * stride_xm + offs_k.to(_TL.int64)[None, :] * stride_xk
        w_ptrs = w_ptr + offs_k.to(_TL.int64)[:, None] * stride_wk + offs_n.to(_TL.int64)[None, :] * stride_wn
        for kt in range(0, _TL.cdiv(K, BLOCK_K)):
            k_mask = (kt * BLOCK_K + offs_k) < K
            a = _TL.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = _TL.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if USE_IEEE_FP32:
                acc = _TL.dot(a, b, acc, input_precision="ieee")
            else:
                acc = _TL.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            w_ptrs += BLOCK_K * stride_wk
        if HAS_BIAS:
            acc = acc + _TL.load(bias_ptr + offs_n.to(_TL.int64), mask=n_mask, other=0.0).to(_TL.float32)[None, :]
        y_ptrs = y_ptr + offs_m.to(_TL.int64)[:, None] * stride_ym + offs_n.to(_TL.int64)[None, :] * stride_yn
        _TL.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @_TRITON.jit
    def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride_xm, stride_ym, D, eps, BLOCK_D: _TL.constexpr):
        row = _TL.program_id(axis=0).to(_TL.int64)
        offs_d = _TL.arange(0, BLOCK_D)
        d_mask = offs_d < D
        x_row = _TL.load(x_ptr + row * stride_xm + offs_d, mask=d_mask, other=0.0).to(_TL.float32)
        w_row = _TL.load(w_ptr + offs_d, mask=d_mask, other=0.0).to(_TL.float32)
        var = _TL.sum(x_row * x_row, axis=0) / _TL.full((), D, dtype=_TL.float32)
        y_row = (x_row * _TL.rsqrt(var + eps) * w_row).to(y_ptr.dtype.element_ty)
        _TL.store(y_ptr + row * stride_ym + offs_d, y_row, mask=d_mask)


def batch_invariant_linear(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    max_batch_m: int = MAX_BATCH_INVARIANT_M,
    force_reference: bool = False,
) -> Any:
    """Batch-invariant decode linear projection `Y = X @ W.T + bias` (`max_abs_diff == 0.0` across `B=1..16`)."""
    assert _TORCH is not None
    orig_shape = tuple(int(d) for d in x.shape)
    k_dim = orig_shape[-1]
    n_dim = int(weight.shape[0])
    x_2d = x.reshape(-1, k_dim).contiguous()
    m_dim = int(x_2d.shape[0])

    if m_dim > max_batch_m:
        return _TORCH.nn.functional.linear(x, weight, bias)

    if (not force_reference) and has_triton_cuda_backend() and x_2d.is_cuda and x_2d.dtype in (_TORCH.bfloat16, _TORCH.float16, _TORCH.float32):
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else x_2d.new_empty((1,))
        y = _TORCH.empty((m_dim, n_dim), dtype=x_2d.dtype, device=x_2d.device)
        block_n = select_fixed_block_n(n_dim)
        grid = (_TRITON.cdiv(n_dim, block_n), _TRITON.cdiv(m_dim, FIXED_BLOCK_M))
        _decode_linear_kernel[grid](
            x_2d, w_c, b_c, y, m_dim, n_dim, k_dim,
            x_2d.stride(0), x_2d.stride(1), w_c.stride(0), w_c.stride(1), y.stride(0), y.stride(1),
            HAS_BIAS=(bias is not None), USE_IEEE_FP32=(x_2d.dtype == _TORCH.float32),
            BLOCK_M=FIXED_BLOCK_M, BLOCK_N=block_n, BLOCK_K=FIXED_BLOCK_K,
        )
        return y.reshape(*orig_shape[:-1], n_dim)

    # Fixed ascending K-tile FP32 reference: bit-identical across all M=1..16 on CPU or CUDA.
    acc = _TORCH.zeros((m_dim, n_dim), dtype=_TORCH.float32, device=x_2d.device)
    for k0 in range(0, k_dim, FIXED_BLOCK_K):
        k1 = min(k_dim, k0 + FIXED_BLOCK_K)
        prod = x_2d[:, k0:k1].to(_TORCH.float32)[:, None, :] * weight[:, k0:k1].to(_TORCH.float32)[None, :, :]
        tile = _TORCH.zeros((m_dim, n_dim), dtype=_TORCH.float32, device=x_2d.device)
        for j in range(k1 - k0):
            tile = tile + prod[:, :, j]
        acc = acc + tile
    if bias is not None:
        acc = acc + bias.to(_TORCH.float32).unsqueeze(0)
    return acc.to(x.dtype).reshape(*orig_shape[:-1], n_dim)


def batch_invariant_rmsnorm(x: Any, weight: Any, eps: float = 1e-6, *, force_reference: bool = False) -> Any:
    """Single-CTA per-row RMSNorm producing identical bits across `B=1..16`."""
    assert _TORCH is not None
    orig_shape = tuple(int(d) for d in x.shape)
    d_dim = orig_shape[-1]
    x_2d = x.reshape(-1, d_dim).contiguous()
    m_dim = int(x_2d.shape[0])

    if (not force_reference) and has_triton_cuda_backend() and x_2d.is_cuda and d_dim <= 16384:
        block_d = 1 << (d_dim - 1).bit_length()
        w_c = weight.contiguous()
        y = _TORCH.empty_like(x_2d)
        _rmsnorm_kernel[(m_dim,)](x_2d, w_c, y, x_2d.stride(0), y.stride(0), d_dim, float(eps), BLOCK_D=block_d)
        return y.reshape(orig_shape)

    xf = x_2d.to(_TORCH.float32)
    var = (xf * xf).sum(dim=-1, keepdim=True) / float(d_dim)
    out = (xf * _TORCH.rsqrt(var + float(eps)) * weight.to(_TORCH.float32)).to(x.dtype)
    return out.reshape(orig_shape)


def batch_invariant_sdpa(q: Any, k: Any, v: Any, *, scale: float | None = None) -> Any:
    """Per-row independent FP32 scaled dot-product attention (`[B, H, 1, D]`) invariant to `B`."""
    assert _TORCH is not None
    inv_sqrt = float(scale) if scale is not None else (float(q.shape[-1]) ** -0.5)
    rows = []
    for b in range(int(q.shape[0])):
        qf = q[b : b + 1].to(_TORCH.float32)
        kf = k[b : b + 1].to(_TORCH.float32)
        vf = v[b : b + 1].to(_TORCH.float32)
        scores = _TORCH.matmul(qf, kf.transpose(-2, -1)) * inv_sqrt
        probs = _TORCH.softmax(scores, dim=-1)
        rows.append(_TORCH.matmul(probs, vf).to(q.dtype))
    return _TORCH.cat(rows, dim=0)


def extract_linear_weight_bias(mod: Any) -> tuple[Any, Any | None] | None:
    """Safely extract `(weight_2d, bias_1d_or_None)` from `nn.Linear` or unquantized vLLM linear wrappers."""
    if mod is None:
        return None
    if getattr(mod, "quant_method", None) is not None:
        if "unquantized" not in type(mod.quant_method).__name__.lower():
            return None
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


def extract_rmsnorm_weight_eps(mod: Any) -> tuple[Any, float] | None:
    """Extract `(weight_1d, eps)` from RMSNorm modules (or MoT wrapper exposing `.und_norm`)."""
    if mod is None:
        return None
    cand = getattr(mod, "und_norm", mod)
    w = getattr(cand, "weight", None)
    if w is None or getattr(w, "ndim", 0) != 1:
        return None
    eps = getattr(cand, "variance_epsilon", getattr(cand, "eps", 1e-6))
    return w, float(eps)


def _add_optional_bias(out: Any, bias: Any | None) -> Any:
    if bias is None:
        return out
    if _TORCH is not None and _TORCH.is_tensor(out) and _TORCH.is_tensor(bias) and bias.dtype != out.dtype:
        return out + bias.to(dtype=out.dtype)
    return out + bias


def apply_batch_invariant_linear(
    mod: Any,
    x: Any,
    *,
    return_tuple: bool = False,
    max_batch_m: int = MAX_BATCH_INVARIANT_M,
) -> Any:
    """Run `mod(x)` through `batch_invariant_linear` when `mod` exposes a plain TP=1 2D weight matrix."""
    if int(getattr(mod, "tp_size", 1) or 1) > 1:
        return mod(x)
    wb = extract_linear_weight_bias(mod)
    if wb is None:
        return mod(x)
    w, b = wb
    skip_bias = bool(getattr(mod, "skip_bias_add", False))
    eff_bias = None if (skip_bias and return_tuple) else b
    if _TORCH is not None and _TORCH.is_tensor(x) and _TORCH.is_tensor(w) and x.dtype != w.dtype:
        x = x.to(w.dtype)
    out = batch_invariant_linear(x, w, eff_bias, max_batch_m=max_batch_m)
    if return_tuple:
        return out, (b if skip_bias else None)
    return out


def apply_batch_invariant_rmsnorm(mod: Any, x: Any) -> Any:
    """Run `mod(x)` through `batch_invariant_rmsnorm` when `mod` exposes a 1D weight + eps."""
    we = extract_rmsnorm_weight_eps(mod)
    if we is None:
        return mod(x)
    w, eps = we
    if hasattr(x, "shape") and int(x.shape[-1]) != int(w.shape[0]):
        return mod(x)
    return batch_invariant_rmsnorm(x, w, eps=eps)


def apply_batch_invariant_mlp(mlp_mod: Any, x: Any, *, max_batch_m: int = MAX_BATCH_INVARIANT_M) -> Any:
    """Execute a Qwen2/BAGEL SwiGLU MLP using batch-invariant decode GEMMs for all projections."""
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
        gu_out = _add_optional_bias(gu_res[0], gu_res[1]) if isinstance(gu_res, tuple) else gu_res
        down_res = apply_batch_invariant_linear(down, act_fn(gu_out), return_tuple=True, max_batch_m=max_batch_m)
        return _add_optional_bias(down_res[0], down_res[1]) if isinstance(down_res, tuple) else down_res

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
        g_out = _add_optional_bias(g_res[0], g_res[1]) if isinstance(g_res, tuple) else g_res
        u_res = apply_batch_invariant_linear(up, x, return_tuple=True, max_batch_m=max_batch_m)
        u_out = _add_optional_bias(u_res[0], u_res[1]) if isinstance(u_res, tuple) else u_res
        d_res = apply_batch_invariant_linear(down, act_fn(g_out) * u_out, return_tuple=True, max_batch_m=max_batch_m)
        return _add_optional_bias(d_res[0], d_res[1]) if isinstance(d_res, tuple) else d_res

    return mlp_mod(x)
