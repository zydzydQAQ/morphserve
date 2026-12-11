"""Interface tests for lossless kernels: E1 LECP CoW KV, E2 GPU Loopback, and E3 Batch-Invariant Decode."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch

from crossfade.kernels import (
    SharedPrefixCache,
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    cow_fork_context,
    detect_lecp_prefix_len,
    extract_linear_weight_bias,
    extract_rmsnorm_weight_eps,
    has_triton_cuda_backend,
    patchify_gpu,
    pil_bicubic_resize_gpu,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
)
from crossfade.runtime.vmm import VmmKvCache


def test_e1_lecp_cow_fork_and_three_way_cfg_sharing() -> None:
    parent = VmmKvCache(num_layers=2)
    shared_k = torch.randn(40, 2, 8, dtype=torch.float32)
    shared_v = torch.randn(40, 2, 8, dtype=torch.float32)
    for l in range(2):
        parent.append_layer(l, shared_k + l, shared_v + l)

    ctx = {"kv_lens": [40], "ropes": [40], "past_key_values": parent}
    branch_text = cow_fork_context(ctx, prefix_len=36)["past_key_values"]
    branch_img = cow_fork_context(ctx, prefix_len=36)["past_key_values"]
    assert detect_lecp_prefix_len(parent, branch_text) == 36
    assert branch_text.key_cache[0].data_ptr() == parent.key_cache[0].data_ptr()

    merged = SharedPrefixCache.from_branch_caches([parent, branch_text, branch_img], min_shared_tokens=16)
    assert merged.shared_prefix_len == 36
    assert merged.kv_reduction_ratio > 2.5

    # Cloned fork isolates storage from parent.
    cloned_child = cow_fork_context(ctx, prefix_len=36, clone_slices=True)["past_key_values"]
    assert cloned_child.key_cache[0].data_ptr() != parent.key_cache[0].data_ptr()
    SharedPrefixCache.clear_memo()


def test_e2_pil_bicubic_gpu_matches_pillow_bit_for_bit() -> None:
    rng = np.random.default_rng(2026)
    arr_hwc = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pil_ref = np.asarray(Image.fromarray(arr_hwc).resize((40, 40), Image.BICUBIC), dtype=np.uint8)

    chw_f32 = np.transpose(arr_hwc, (2, 0, 1)).astype(np.float32)
    gpu_out = pil_bicubic_resize_gpu(torch.from_numpy(chw_f32), 40, 40).permute(1, 2, 0).to(torch.uint8).numpy()
    assert np.array_equal(gpu_out, pil_ref)

    patches = patchify_gpu(torch.from_numpy(chw_f32), 8)
    assert patches.shape == (64, 3 * 8 * 8)


def test_e3_batch_invariant_linear_and_rmsnorm_bit_exact() -> None:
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


def test_e1_lossless_cow_cfg_attention_matches_reference() -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    q_len, l_pre, h_q, h_kv, head_dim = 64, 320, 8, 2, 64

    q_list = [torch.randn(q_len, h_q, head_dim, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    k_loc = [torch.randn(q_len, h_kv, head_dim, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    v_loc = [torch.randn(q_len, h_kv, head_dim, device=dev, dtype=dt) * 0.5 for _ in range(3)]
    k_pre = torch.randn(l_pre, h_kv, head_dim, device=dev, dtype=dt) * 0.5
    v_pre = torch.randn(l_pre, h_kv, head_dim, device=dev, dtype=dt) * 0.5
    k_suf = [torch.randn(16, h_kv, head_dim, device=dev, dtype=dt) * 0.5, None, torch.randn(24, h_kv, head_dim, device=dev, dtype=dt) * 0.5]
    v_suf = [torch.randn(16, h_kv, head_dim, device=dev, dtype=dt) * 0.5, None, torch.randn(24, h_kv, head_dim, device=dev, dtype=dt) * 0.5]

    ref = shared_prefix_cfg_attention_ref(q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf, fp32_accum=True)
    got = shared_prefix_cfg_attention(q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf)
    tol = 2e-2 if dt == torch.bfloat16 else 1e-4
    for b in range(3):
        assert got[b].shape == ref[b].shape
        assert float((got[b].float() - ref[b].float()).abs().max().item()) < tol


def test_e3_triton_cuda_and_extractor_helpers_bit_exact() -> None:
    import torch.nn as nn

    lin = nn.Linear(64, 32, bias=True, dtype=torch.bfloat16)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    wb = extract_linear_weight_bias(lin)
    assert wb is not None
    w, b = wb
    y_b4 = batch_invariant_linear(x, w, b)
    assert torch.equal(batch_invariant_linear(x[2:3], w, b)[0], y_b4[2])

    class _DummyNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
            self.variance_epsilon = 1e-6

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return t

    norm = _DummyNorm()
    we = extract_rmsnorm_weight_eps(norm)
    assert we is not None
    nw, neps = we
    rn_b4 = batch_invariant_rmsnorm(x, nw, eps=neps)
    assert torch.equal(batch_invariant_rmsnorm(x[1:2], nw, eps=neps)[0], rn_b4[1])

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
