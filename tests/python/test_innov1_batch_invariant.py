"""Unit tests for Innovation 1: Decode-Only Batch-Invariant Triton GEMM (`Bit-Exact B > 1`).

Runs both offline on WSL (NumPy reference backend + interceptor wiring test) and inside
the Kairos CUDA/Triton container (automatically exercising real `torch` / Triton when present).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from morphserve.kernels.batch_invariant_gemm import (
    FIXED_BLOCK_K,
    MAX_BATCH_INVARIANT_M,
    apply_batch_invariant_linear,
    apply_batch_invariant_mlp,
    batch_invariant_linear,
    batch_invariant_linear_ref,
    env_batch_invariant_decode_enabled,
    extract_linear_weight_bias,
    select_fixed_block_n,
)


def test_select_fixed_block_n_depends_only_on_n():
    assert select_fixed_block_n(3584) == 32
    assert select_fixed_block_n(4608) == 32
    assert select_fixed_block_n(8192) == 32
    assert select_fixed_block_n(37888) == 64
    assert select_fixed_block_n(152064) == 64


@pytest.mark.parametrize("shape_nk", [(64, 128), (77, 131), (19, 3), (32, FIXED_BLOCK_K + 7)])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_numpy_bit_exact_b1_vs_b2_b4_b8_b16(shape_nk, with_bias, dtype):
    rng = np.random.default_rng(1234)
    n_dim, k_dim = shape_nk
    x_full = rng.standard_normal((MAX_BATCH_INVARIANT_M, k_dim)).astype(dtype)
    w = (rng.standard_normal((n_dim, k_dim)) * (k_dim**-0.5)).astype(dtype)
    bias = (rng.standard_normal((n_dim,)) * 0.05).astype(dtype) if with_bias else None

    b1_rows = [batch_invariant_linear(x_full[i : i + 1], w, bias) for i in range(MAX_BATCH_INVARIANT_M)]
    for b in (1, 2, 4, 8, MAX_BATCH_INVARIANT_M):
        yb = batch_invariant_linear(x_full[:b], w, bias)
        ref = np.concatenate(b1_rows[:b], axis=0)
        assert yb.dtype == dtype
        assert yb.shape == (b, n_dim)
        # Strict bit equality (`max_abs_diff == 0.0` AND identical bit pattern)
        assert np.array_equal(yb, ref)
        assert float(np.max(np.abs(yb.astype(np.float32) - ref.astype(np.float32)))) == 0.0


def test_3d_input_empty_batch_and_prefill_fallback():
    rng = np.random.default_rng(7)
    w = rng.standard_normal((40, 70)).astype(np.float32)
    b = rng.standard_normal((40,)).astype(np.float32)

    # 3D [1, B, K] input must preserve leading shape and stay bit-exact vs B=1
    x3 = rng.standard_normal((1, 4, 70)).astype(np.float32)
    y3 = batch_invariant_linear(x3, w, b)
    assert y3.shape == (1, 4, 40)
    for i in range(4):
        y1 = batch_invariant_linear(x3[:, i : i + 1, :], w, b)
        assert np.array_equal(y3[:, i : i + 1, :], y1)

    # Empty batch M=0 returns empty array with expected output shape
    x_empty = np.empty((0, 70), dtype=np.float32)
    y_empty = batch_invariant_linear(x_empty, w, b)
    assert y_empty.shape == (0, 40)
    assert y_empty.dtype == np.float32

    # Compute-bound Prefill/DiT M > MAX_BATCH_INVARIANT_M delegates cleanly to standard matmul
    x_prefill = rng.standard_normal((MAX_BATCH_INVARIANT_M + 5, 70)).astype(np.float32)
    y_prefill = batch_invariant_linear(x_prefill, w, b)
    expected = x_prefill @ w.T + b[None, :]
    assert y_prefill.shape == expected.shape
    assert np.allclose(y_prefill, expected, atol=1e-4)

    # Incompatible K raises ValueError
    with pytest.raises(ValueError, match="incompatible"):
        batch_invariant_linear(rng.standard_normal((2, 11)).astype(np.float32), w, b)


def test_extract_and_apply_linear_and_mlp_wrappers():
    rng = np.random.default_rng(99)
    w_qkv = rng.standard_normal((24, 16)).astype(np.float32)
    b_qkv = rng.standard_normal((24,)).astype(np.float32)

    class _PlainLinear:
        def __init__(self, weight, bias=None, *, tp_size=1, quant_method=None, skip_bias_add=False):
            self.weight = weight
            self.bias = bias
            self.tp_size = tp_size
            self.quant_method = quant_method
            self.skip_bias_add = skip_bias_add
            self.fallback_calls = 0

        def __call__(self, x):
            self.fallback_calls += 1
            return (x @ self.weight.T, self.bias)

    class _UnquantizedMethod:
        pass

    class _Fp8QuantMethod:
        pass

    # Unwrapped plain linear + UnquantizedMethod -> extracted
    mod_ok = _PlainLinear(w_qkv, b_qkv, quant_method=_UnquantizedMethod())
    assert extract_linear_weight_bias(mod_ok) is not None

    # Wrapped `.und_proj` -> extracted
    wrapper = SimpleNamespace(und_proj=mod_ok)
    assert extract_linear_weight_bias(wrapper) is not None

    # Quantized layer -> rejected cleanly and falls back to mod(x)
    mod_quant = _PlainLinear(w_qkv, b_qkv, quant_method=_Fp8QuantMethod())
    assert extract_linear_weight_bias(mod_quant) is None
    x = rng.standard_normal((4, 16)).astype(np.float32)
    out_q, _ = apply_batch_invariant_linear(mod_quant, x, return_tuple=True)
    assert mod_quant.fallback_calls == 1
    assert out_q.shape == (4, 24)

    # TP>1 -> falls back to mod(x) (preserves all-reduce semantics)
    mod_tp2 = _PlainLinear(w_qkv, b_qkv, tp_size=2)
    apply_batch_invariant_linear(mod_tp2, x, return_tuple=True)
    assert mod_tp2.fallback_calls == 1

    # skip_bias_add=True returns un-added output + bias in tuple
    mod_skip = _PlainLinear(w_qkv, b_qkv, skip_bias_add=True)
    out_no_b, b_ret = apply_batch_invariant_linear(mod_skip, x, return_tuple=True)
    assert mod_skip.fallback_calls == 0
    assert np.array_equal(b_ret, b_qkv)
    assert np.array_equal(out_no_b, batch_invariant_linear_ref(x, w_qkv, None))

    # vLLM Pattern A SwiGLU MLP (`gate_up_proj` + `act_fn` + `down_proj`)
    w_gu = rng.standard_normal((32, 16)).astype(np.float32)
    w_dn = rng.standard_normal((16, 16)).astype(np.float32)

    def _silu_and_mul(gu):
        g, u = np.split(gu, 2, axis=-1)
        return (g / (1.0 + np.exp(-g))) * u

    mlp = SimpleNamespace(
        gate_up_proj=_PlainLinear(w_gu, None),
        down_proj=_PlainLinear(w_dn, None),
        act_fn=_silu_and_mul,
    )
    y_mlp_b4 = apply_batch_invariant_mlp(mlp, x)
    assert mlp.gate_up_proj.fallback_calls == 0
    assert mlp.down_proj.fallback_calls == 0
    for i in range(4):
        y_mlp_b1 = apply_batch_invariant_mlp(mlp, x[i : i + 1])
        assert np.array_equal(y_mlp_b4[i : i + 1], y_mlp_b1)


def test_env_toggle_and_interceptor_flag(monkeypatch):
    monkeypatch.delenv("MORPHSERVE_BATCH_INVARIANT_DECODE", raising=False)
    assert env_batch_invariant_decode_enabled() is False
    monkeypatch.setenv("MORPHSERVE_BATCH_INVARIANT_DECODE", "1")
    assert env_batch_invariant_decode_enabled() is True

    from morphserve.worker.bagel_interceptor import BagelExecutionInterceptor

    fake_pipe = SimpleNamespace(
        bagel=SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[])))
    )
    interceptor = BagelExecutionInterceptor(fake_pipe, batch_invariant_decode=False)
    assert interceptor.batch_invariant_decode is False
    interceptor.set_batch_invariant_decode(True)
    assert interceptor.batch_invariant_decode is True
    assert interceptor.batch_invariant_gemm_calls == 0


def test_torch_optional_cuda_or_cpu_bit_exact():
    torch = pytest.importorskip("torch")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(0)
    x = torch.randn((8, 130), dtype=dtype, device=device)
    w = torch.randn((70, 130), dtype=dtype, device=device) * (130**-0.5)
    b = torch.randn((70,), dtype=dtype, device=device) * 0.01

    rows = [batch_invariant_linear(x[i : i + 1], w, b) for i in range(8)]
    for bs in (1, 2, 4, 8):
        y = batch_invariant_linear(x[:bs], w, b)
        ref = torch.cat(rows[:bs], dim=0)
        assert torch.equal(y, ref)


def test_batch_invariant_rmsnorm_bit_exact():
    from morphserve.kernels import apply_batch_invariant_rmsnorm, batch_invariant_rmsnorm

    torch = pytest.importorskip("torch")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(7)
    x = torch.randn((8, 3584), dtype=dtype, device=device)
    w = torch.randn((3584,), dtype=dtype, device=device)
    mod = SimpleNamespace(weight=w, variance_epsilon=1e-6)

    rows = [batch_invariant_rmsnorm(x[i : i + 1], w, eps=1e-6) for i in range(8)]
    for bs in (1, 2, 4, 8):
        y = apply_batch_invariant_rmsnorm(mod, x[:bs])
        ref = torch.cat(rows[:bs], dim=0)
        assert torch.equal(y, ref)
