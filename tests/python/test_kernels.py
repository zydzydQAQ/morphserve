"""Interface tests for lossless kernels: E1 LECP CoW KV, E2 GPU Loopback, and E3 Batch-Invariant Decode."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch

from crossfade.kernels import (
    SharedPrefixCache,
    apply_batch_invariant_linear,
    apply_batch_invariant_mlp,
    apply_batch_invariant_rmsnorm,
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    batch_invariant_sdpa,
    clear_loopback_caches,
    cow_fork_context,
    detect_lecp_prefix_len,
    has_triton_cuda_backend,
    pil_bicubic_resize_gpu,
    pil_bicubic_resize_np,
    rebind_cow_prefix,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
    should_use_cascade_cfg_split,
    tv_bicubic_u8_resize_gpu,
)
from crossfade.runtime.vmm import VmmKvCache


def test_e1_lecp_cow_fork_rebind_and_three_way_cfg_sharing() -> None:
    parent = VmmKvCache(num_layers=2)
    shared_k = torch.randn(40, 2, 8, dtype=torch.float32)
    shared_v = torch.randn(40, 2, 8, dtype=torch.float32)
    for l in range(2):
        parent.append_layer(l, shared_k + l, shared_v + l)

    ctx = {"kv_lens": [40], "ropes": [40], "past_key_values": parent}
    branch_text = cow_fork_context(ctx, prefix_len=36)["past_key_values"]
    branch_img = cow_fork_context(ctx, prefix_len=36)["past_key_values"]
    assert detect_lecp_prefix_len(parent, branch_text) == 36

    merged = SharedPrefixCache.from_branch_caches([parent, branch_text, branch_img], min_shared_tokens=16)
    assert merged.shared_prefix_len == 36
    assert merged.kv_reduction_ratio > 2.5

    # Rebind a cloned child back onto parent storage zero-copy.
    cloned_child = cow_fork_context(ctx, prefix_len=36, clone_slices=True)["past_key_values"]
    assert rebind_cow_prefix(parent, cloned_child, prefix_len=36) == 36
    assert cloned_child.key_cache[0].data_ptr() == parent.key_cache[0].data_ptr()
    SharedPrefixCache.clear_memo()


def test_e2_pil_bicubic_gpu_matches_pillow_bit_for_bit() -> None:
    rng = np.random.default_rng(2026)
    arr_hwc = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pil_ref = np.asarray(Image.fromarray(arr_hwc).resize((40, 40), Image.BICUBIC), dtype=np.uint8)

    chw_f32 = np.transpose(arr_hwc, (2, 0, 1)).astype(np.float32)
    np_out = np.transpose(pil_bicubic_resize_np(chw_f32, 40, 40), (1, 2, 0)).astype(np.uint8)
    gpu_out = pil_bicubic_resize_gpu(torch.from_numpy(chw_f32), 40, 40).permute(1, 2, 0).to(torch.uint8).numpy()

    assert np.array_equal(np_out, pil_ref)
    assert np.array_equal(gpu_out, pil_ref)

    tv_out = tv_bicubic_u8_resize_gpu(torch.from_numpy(np.transpose(arr_hwc, (2, 0, 1))), 32, 32)
    assert tv_out.shape == (3, 32, 32) and tv_out.dtype == torch.uint8
    clear_loopback_caches()


def test_e3_batch_invariant_linear_rmsnorm_and_sdpa_bit_exact() -> None:
    torch.manual_seed(7)
    x_batch = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(64, 128, dtype=torch.bfloat16)
    b = torch.randn(64, dtype=torch.bfloat16)

    y_b4 = batch_invariant_linear(x_batch, w, b, force_reference=True)
    for row in range(4):
        y_b1 = batch_invariant_linear(x_batch[row : row + 1], w, b, force_reference=True)
        assert torch.equal(y_b1[0], y_b4[row])

    rw = torch.ones(128, dtype=torch.bfloat16)
    rn_b4 = batch_invariant_rmsnorm(x_batch, rw, force_reference=True)
    for row in range(4):
        rn_b1 = batch_invariant_rmsnorm(x_batch[row : row + 1], rw, force_reference=True)
        assert torch.equal(rn_b1[0], rn_b4[row])

    q = torch.randn(4, 4, 1, 16, dtype=torch.bfloat16)
    k = torch.randn(4, 4, 12, 16, dtype=torch.bfloat16)
    v = torch.randn(4, 4, 12, 16, dtype=torch.bfloat16)
    attn_b4 = batch_invariant_sdpa(q, k, v)
    for row in range(4):
        attn_b1 = batch_invariant_sdpa(q[row : row + 1], k[row : row + 1], v[row : row + 1])
        assert torch.equal(attn_b1[0], attn_b4[row])


def test_e1_flash_prefix_cfg_attention_matches_reference() -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    q_len, l_pre, h_q, h_kv, head_dim = 64, 320, 8, 2, 64
    assert should_use_cascade_cfg_split(q_len, l_pre, 2)

    q_list = [torch.randn(q_len, h_q, head_dim, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    k_loc = [torch.randn(q_len, h_kv, head_dim, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    v_loc = [torch.randn(q_len, h_kv, head_dim, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    k_pre = torch.randn(l_pre, h_kv, head_dim, device=dev, dtype=dt) * 0.5
    v_pre = torch.randn(l_pre, h_kv, head_dim, device=dev, dtype=dt) * 0.5
    k_suf = [torch.randn(16, h_kv, head_dim, device=dev, dtype=dt) * 0.5, None, torch.randn(24, h_kv, head_dim, device=dev, dtype=dt) * 0.5]
    v_suf = [torch.randn(16, h_kv, head_dim, device=dev, dtype=dt) * 0.5, None, torch.randn(24, h_kv, head_dim, device=dev, dtype=dt) * 0.5]

    ref = shared_prefix_cfg_attention_ref(q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf, fp32_accum=True)
    got = shared_prefix_cfg_attention(q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf, backend="cascade_cfg")
    tol = 2e-2 if dt == torch.bfloat16 else 1e-4
    for b in range(3):
        assert got[b].shape == ref[b].shape
        assert float((got[b].float() - ref[b].float()).abs().max().item()) < tol


def test_e3_triton_cuda_and_module_wrappers_bit_exact() -> None:
    import torch.nn as nn

    lin = nn.Linear(64, 32, bias=True, dtype=torch.bfloat16)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    y_b4 = apply_batch_invariant_linear(lin, x)
    assert torch.equal(apply_batch_invariant_linear(lin, x[2:3])[0], y_b4[2])

    class _DummyNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
            self.variance_epsilon = 1e-6

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return t

    norm = _DummyNorm()
    rn_b4 = apply_batch_invariant_rmsnorm(norm, x)
    assert torch.equal(apply_batch_invariant_rmsnorm(norm, x[1:2])[0], rn_b4[1])

    class _DummyMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)
            self.act_fn = nn.SiLU()

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(t)) * self.up_proj(t))

    mlp = _DummyMlp()
    m_b4 = apply_batch_invariant_mlp(mlp, x)
    assert torch.equal(apply_batch_invariant_mlp(mlp, x[0:1])[0], m_b4[0])

    if has_triton_cuda_backend():
        for dt in (torch.bfloat16, torch.float32):
            xc = torch.randn(4, 128, device="cuda:0", dtype=dt)
            wc = torch.randn(64, 128, device="cuda:0", dtype=dt)
            bc = torch.randn(64, device="cuda:0", dtype=dt)
            yc4 = batch_invariant_linear(xc, wc, bc, force_reference=False)
            for row in range(4):
                yc1 = batch_invariant_linear(xc[row : row + 1], wc, bc, force_reference=False)
                assert torch.equal(yc1[0], yc4[row])
            rwc = torch.ones(128, device="cuda:0", dtype=dt)
            rc4 = batch_invariant_rmsnorm(xc, rwc, force_reference=False)
            assert torch.equal(batch_invariant_rmsnorm(xc[3:4], rwc, force_reference=False)[0], rc4[3])
