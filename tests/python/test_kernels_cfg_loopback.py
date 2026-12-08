"""Public-seam TDD tests for `LECP CoW`, `FlashPrefix-CFG`, and `GpuInPlaceLoopback`."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from morphserve.kernels import (
    GpuInPlaceLoopback,
    SharedPrefixCache,
    cow_fork_context,
    decode_latent_to_u8_gpu,
    detect_lecp_prefix_len,
    pil_bicubic_resize_gpu,
    pil_bicubic_resize_np,
    prepare_vae_images_gpu,
    rebind_cow_prefix,
    shared_prefix_cfg_attention,
    shared_prefix_cfg_attention_ref,
    should_use_cascade_cfg_split,
    should_use_flash_prefix_split,
)
from morphserve.vmm import VmmNaiveCache


@pytest.mark.parametrize(
    "q_len,l_shared,num_shared_branches,expected",
    [
        # Invalid / degenerate inputs
        (0, 1024, 2, False),
        (128, 512, 1, False),
        (100, 255, 2, False),
        # Q <= 2048 regime: L_shared >= max(256, int(1.5 * Q))
        (100, 256, 2, True),
        (1024, 1535, 2, False),
        (1024, 1536, 2, True),
        (2048, 3071, 2, False),
        (2048, 3072, 2, True),
        # Q > 2048 regime: L_shared >= 4 * Q
        (2049, 8195, 2, False),
        (2049, 8196, 2, True),
        (4096, 16383, 3, False),
        (4096, 16384, 3, True),
    ],
)
def test_flash_prefix_split_threshold_boundaries(
    q_len: int,
    l_shared: int,
    num_shared_branches: int,
    expected: bool,
) -> None:
    assert should_use_flash_prefix_split is should_use_cascade_cfg_split
    assert should_use_flash_prefix_split(q_len, l_shared, num_shared_branches) is expected


@pytest.mark.parametrize("target_hw", [(384, 384), (256, 384), (512, 512)])
def test_pil_bicubic_resize_np_bit_exact_to_pillow(target_hw: tuple[int, int]) -> None:
    PIL_Image = pytest.importorskip("PIL.Image")

    rng = np.random.default_rng(2026)
    img_hwc = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    target_h, target_w = target_hw

    pil_ref = np.asarray(
        PIL_Image.fromarray(img_hwc, mode="RGB").resize((target_w, target_h), PIL_Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    img_chw_f32 = np.transpose(img_hwc, (2, 0, 1)).astype(np.float32)
    got_chw = pil_bicubic_resize_np(img_chw_f32, target_h, target_w)
    got_hwc = np.transpose(got_chw, (1, 2, 0)).astype(np.uint8)

    assert got_hwc.shape == pil_ref.shape
    assert int(np.max(np.abs(got_hwc.astype(np.int32) - pil_ref.astype(np.int32)))) == 0


def test_cow_fork_rebind_and_shared_prefix_memo_clearing() -> None:
    torch = pytest.importorskip("torch")

    torch.manual_seed(2026)
    num_layers = 2
    main_cache = VmmNaiveCache(num_layers=num_layers, vmm=None)
    for lidx in range(num_layers):
        main_cache.key_cache[lidx] = torch.randn(64, 4, 32, dtype=torch.float32)
        main_cache.value_cache[lidx] = torch.randn(64, 4, 32, dtype=torch.float32)

    ctx = {"past_key_values": main_cache, "kv_lens": [64], "ropes": [1]}
    forked = cow_fork_context(ctx, prefix_len=48, cache_factory=lambda n: VmmNaiveCache(n, vmm=None))
    cfg_text = forked["past_key_values"]
    assert forked["kv_lens"] == [48]
    assert cfg_text.key_cache[0].data_ptr() == main_cache.key_cache[0].data_ptr()
    assert detect_lecp_prefix_len(main_cache, cfg_text) == 48

    # Simulate main cache reallocation on token append (`torch.cat`), breaking pointer identity
    for lidx in range(num_layers):
        extra_k = torch.randn(16, 4, 32, dtype=torch.float32)
        extra_v = torch.randn(16, 4, 32, dtype=torch.float32)
        main_cache.key_cache[lidx] = torch.cat([main_cache.key_cache[lidx], extra_k], dim=0)
        main_cache.value_cache[lidx] = torch.cat([main_cache.value_cache[lidx], extra_v], dim=0)
    assert cfg_text.key_cache[0].data_ptr() != main_cache.key_cache[0].data_ptr()

    # `rebind_cow_prefix` restores O(1) pointer aliasing to `main_cache[:48]`
    rebound = rebind_cow_prefix(main_cache, cfg_text, prefix_len=48)
    assert rebound == 48
    for lidx in range(num_layers):
        assert cfg_text.key_cache[lidx].data_ptr() == main_cache.key_cache[lidx].data_ptr()
        assert cfg_text.value_cache[lidx].data_ptr() == main_cache.value_cache[lidx].data_ptr()
        assert torch.equal(cfg_text.key_cache[lidx], main_cache.key_cache[lidx][:48])

    # Unshared third branch (`cfg_img`) with distinct content
    cfg_img = VmmNaiveCache(num_layers=num_layers, vmm=None)
    for lidx in range(num_layers):
        cfg_img.key_cache[lidx] = torch.randn(20, 4, 32, dtype=torch.float32)
        cfg_img.value_cache[lidx] = torch.randn(20, 4, 32, dtype=torch.float32)

    SharedPrefixCache.clear_memo()
    sp = SharedPrefixCache.from_branch_caches([main_cache, cfg_text, cfg_img], min_shared_tokens=32)
    assert sp.shared_prefix_len == 48
    assert sp.shared_branch_ids == [0, 1]
    assert sp.unshared_branch_ids == [2]
    assert sp.unique_kv_tokens == 48 + 32 + 0 + 20
    assert sp.naive_kv_tokens == 80 + 48 + 20
    assert sp.kv_reduction_ratio == pytest.approx(148.0 / 100.0)

    # Mutate `cfg_text` storage in-place after cloning it away from `main_cache` and verify `clear_memo()` recomputes
    for lidx in range(num_layers):
        cfg_text.key_cache[lidx] = cfg_text.key_cache[lidx].clone()
        cfg_text.value_cache[lidx] = cfg_text.value_cache[lidx].clone()
    SharedPrefixCache.clear_memo()
    sp_after_clone = SharedPrefixCache.from_branch_caches([main_cache, cfg_text, cfg_img], min_shared_tokens=32)
    assert sp_after_clone.shared_prefix_len == 48

    # Diverge token 10 in-place -> after `clear_memo()`, LECP must drop to 10 (< 32 -> unshared)
    cfg_text.key_cache[0][10].add_(100.0)
    SharedPrefixCache.clear_memo()
    sp_diverged = SharedPrefixCache.from_branch_caches([main_cache, cfg_text, cfg_img], min_shared_tokens=32)
    assert sp_diverged.shared_prefix_len == 0
    assert sp_diverged.shared_branch_ids == []


def test_shared_prefix_cfg_attention_parity_and_explicit_workspace_cache() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(2026)

    q_len, h_q, h_kv, head_dim = 24, 8, 4, 64
    sm_scale = 1.0 / math.sqrt(head_dim)
    k_prefix = torch.randn(48, h_kv, head_dim, device=device, dtype=dtype)
    v_prefix = torch.randn(48, h_kv, head_dim, device=device, dtype=dtype)
    q_list = [torch.randn(q_len, h_q, head_dim, device=device, dtype=dtype) for _ in range(3)]
    k_loc_list = [torch.randn(16, h_kv, head_dim, device=device, dtype=dtype) for _ in range(3)]
    v_loc_list = [torch.randn(16, h_kv, head_dim, device=device, dtype=dtype) for _ in range(3)]
    k_suf_list = [
        torch.randn(12, h_kv, head_dim, device=device, dtype=dtype),
        None,
        torch.randn(10, h_kv, head_dim, device=device, dtype=dtype),
    ]
    v_suf_list = [
        torch.randn(12, h_kv, head_dim, device=device, dtype=dtype),
        None,
        torch.randn(10, h_kv, head_dim, device=device, dtype=dtype),
    ]
    shared_branch_ids = [0, 1]

    def sdpa_noncausal(q_4d: Any, k_4d: Any, v_4d: Any, meta: Any) -> Any:
        # `q_4d`: [B, Q, H_q, D], `k_4d`/`v_4d`: [B, K, H_kv, D]
        attn_mask = None
        if meta is not None and getattr(meta, "attn_mask", None) is not None:
            attn_mask = meta.attn_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q_4d.permute(0, 2, 1, 3),
            k_4d.permute(0, 2, 1, 3),
            v_4d.permute(0, 2, 1, 3),
            attn_mask=attn_mask,
            is_causal=False,
            scale=sm_scale,
            enable_gqa=(h_q != h_kv),
        )
        return out.permute(0, 2, 1, 3).contiguous()

    ref_outs = shared_prefix_cfg_attention_ref(
        q_list=q_list,
        k_loc_list=k_loc_list,
        v_loc_list=v_loc_list,
        k_prefix=k_prefix,
        v_prefix=v_prefix,
        shared_branch_ids=shared_branch_ids,
        k_suffix_list=k_suf_list,
        v_suffix_list=v_suf_list,
        sm_scale=sm_scale,
        fp32_accum=(dtype == torch.float32),
    )

    from morphserve.kernels.cfg_prefix_attn import register_attn_kernel_hooks

    ws_cache: dict[tuple[Any, Any], dict[str, Any]] = {}
    meta_cache: dict[tuple[Any, tuple[int, ...]], Any] = {}
    cu_cache: dict[tuple[Any, tuple[int, ...]], Any] = {}

    prev_hooks = register_attn_kernel_hooks(attn_meta_factory=lambda **kw: SimpleNamespace(**kw))
    try:
        got_1 = shared_prefix_cfg_attention(
            q_list=q_list,
            k_loc_list=k_loc_list,
            v_loc_list=v_loc_list,
            k_prefix=k_prefix,
            v_prefix=v_prefix,
            shared_branch_ids=shared_branch_ids,
            k_suffix_list=k_suf_list,
            v_suffix_list=v_suf_list,
            sm_scale=sm_scale,
            attn_noncausal=sdpa_noncausal,
            backend="lossless_varlen",
            direct_ws_cache=ws_cache,
            cu_seqlens_cache=cu_cache,
            attn_meta_cache=meta_cache,
        )
        atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
        for b in range(3):
            assert torch.allclose(got_1[b].float(), ref_outs[b].float(), atol=atol, rtol=1e-4)

        if device.type == "cuda":
            assert len(ws_cache) == 1
            entry_1 = next(iter(ws_cache.values()))
            k_ptr_1 = int(entry_1["k"].data_ptr())
            q_ptr_1 = int(entry_1["q"].data_ptr())

            got_2 = shared_prefix_cfg_attention(
                q_list=q_list,
                k_loc_list=k_loc_list,
                v_loc_list=v_loc_list,
                k_prefix=k_prefix,
                v_prefix=v_prefix,
                shared_branch_ids=shared_branch_ids,
                k_suffix_list=k_suf_list,
                v_suffix_list=v_suf_list,
                sm_scale=sm_scale,
                attn_noncausal=sdpa_noncausal,
                backend="lossless_varlen",
                direct_ws_cache=ws_cache,
                cu_seqlens_cache=cu_cache,
                attn_meta_cache=meta_cache,
            )
            entry_2 = next(iter(ws_cache.values()))
            assert int(entry_2["k"].data_ptr()) == k_ptr_1
            assert int(entry_2["q"].data_ptr()) == q_ptr_1
            for b in range(3):
                assert torch.allclose(got_2[b].float(), ref_outs[b].float(), atol=atol, rtol=1e-4)
    finally:
        register_attn_kernel_hooks(
            attn_meta_factory=prev_hooks.attn_meta_factory,
            fa2_module_names=prev_hooks.fa2_module_names,
        )


def test_gpu_loopback_bicubic_vae_norm_and_context_update_parity() -> None:
    torch = pytest.importorskip("torch")
    PIL_Image = pytest.importorskip("PIL.Image")

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    rng = np.random.default_rng(2026)
    img_hwc = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)

    # 1. Bit-exact Pillow `Image.BICUBIC` resize parity in PyTorch
    pil_ref = np.asarray(
        PIL_Image.fromarray(img_hwc, mode="RGB").resize((384, 384), PIL_Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    img_chw_u8 = torch.from_numpy(np.transpose(img_hwc, (2, 0, 1)).copy()).to(device=device)
    resized_gpu = pil_bicubic_resize_gpu(img_chw_u8.to(torch.float32), 384, 384)
    got_hwc = resized_gpu.to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    assert int(np.max(np.abs(got_hwc.astype(np.int32) - pil_ref.astype(np.int32)))) == 0

    # 2. Bit-exact 0-ULP VAE normalization across all 256 uint8 pixel values
    ramp = torch.arange(256, dtype=torch.uint8, device=device).repeat(3, 256, 1)  # [3, 256, 256]

    class _MinimalBagel:
        latent_downsample = 16
        latent_patch_size = 2
        latent_channel = 4
        max_latent_size = 64
        vit_patch_size = 14
        vit_max_num_patch_per_side = 70

        @staticmethod
        def get_flattened_position_ids(h: int, w: int, stride: int, max_num_patches_per_side: int) -> Any:
            return torch.arange((h // stride) * (w // stride), dtype=torch.long)

        @staticmethod
        def forward_cache_update_vae(_vae: Any, pkv: Any, **kwargs: Any) -> Any:
            pkv["vae_tokens"] = int(kwargs["packed_vae_token_indexes"].numel())
            return pkv

        @staticmethod
        def forward_cache_update_vit(pkv: Any, **kwargs: Any) -> Any:
            pkv["vit_tokens"] = int(kwargs["packed_vit_token_indexes"].numel())
            return pkv

    class _MinimalVae:
        def __init__(self) -> None:
            self._p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32, device=device))
            self.last_lat_shape: tuple[int, ...] | None = None

        def parameters(self):
            yield self._p

        def decode(self, lat: Any) -> Any:
            self.last_lat_shape = tuple(int(d) for d in lat.shape)
            # Include out-of-range values (-1.5, +1.5) and exact boundary values (-1.0, 0.0, +1.0)
            out = torch.zeros((1, 3, 32, 32), device=lat.device, dtype=lat.dtype)
            out[0, :, 0, 0] = -1.5
            out[0, :, 0, 1] = -1.0
            out[0, :, 0, 2] = 0.0
            out[0, :, 0, 3] = 1.0
            out[0, :, 0, 4] = 1.5
            return out

    bagel = _MinimalBagel()
    new_token_ids = {"start_of_image": 100, "end_of_image": 101}
    vae_inp, new_lens, new_rope = prepare_vae_images_gpu(bagel, [ramp], [10], [2], new_token_ids)
    # Compare against independent CPU NumPy/float32 reference (`arr.astype(float32) / 127.5 - 1.0`)
    cpu_ref = torch.from_numpy(ramp.cpu().numpy().astype(np.float32) / np.float32(127.5) - np.float32(1.0)).to(device)
    assert torch.equal(vae_inp["padded_images"][0], cpu_ref)
    assert new_lens == [10 + (256 // 16) * (256 // 16) + 2]
    assert new_rope == [3]

    # 3. `decode_latent_to_u8_gpu` patch un-packing shape & clamping parity
    vae = _MinimalVae()
    dummy_latent = torch.zeros((4, 16), dtype=torch.float32, device=device)  # (32/16)*(32/16)=4, 2*2*4=16
    u8_out = decode_latent_to_u8_gpu(bagel, vae, dummy_latent, (32, 32))
    assert vae.last_lat_shape == (1, 4, 4, 4)
    assert tuple(u8_out.shape) == (3, 32, 32)
    assert u8_out.dtype == torch.uint8
    assert int(u8_out[0, 0, 0].item()) == 0
    assert int(u8_out[0, 0, 1].item()) == 0
    assert int(u8_out[0, 0, 2].item()) == 127
    assert int(u8_out[0, 0, 3].item()) == 255
    assert int(u8_out[0, 0, 4].item()) == 255

    # 4. `GpuInPlaceLoopback` end-to-end context update (VAE + ViT)
    img_proc = SimpleNamespace(
        do_resize=True,
        size={"height": 224, "width": 224},
        resample=3,
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    pipeline = SimpleNamespace(
        bagel=bagel,
        vae=vae,
        image_processor=img_proc,
        new_token_ids=new_token_ids,
        device=device,
        od_config=SimpleNamespace(dtype=torch.float32),
    )
    loopback = GpuInPlaceLoopback(pipeline)
    ctx: dict[str, Any] = {"past_key_values": {}, "kv_lens": [10], "ropes": [1]}
    updated = loopback.update_context_from_u8_gpu(ctx, ramp, update_vae=True, update_vit=True)
    expected_vae_toks = (256 // 16) * (256 // 16)
    expected_vit_toks = (224 // 14) * (224 // 14)
    assert updated["past_key_values"]["vae_tokens"] == expected_vae_toks
    assert updated["past_key_values"]["vit_tokens"] == expected_vit_toks
    assert updated["kv_lens"] == [10 + (expected_vae_toks + 2) + (expected_vit_toks + 2)]
    assert updated["ropes"] == [3]

    # 5. `_patchify_gpu` uses official BAGEL `nhwpqc` layout and `_patch_vllm_omni_bagel_vit` applies `post_layernorm` idempotently
    from morphserve.kernels.gpu_loopback import _patchify_gpu
    from morphserve.models.bagel_loader import _patch_vllm_omni_bagel_vit

    tiny = torch.arange(3 * 2 * 2, dtype=torch.float32, device=device).reshape(3, 2, 2)
    patched = _patchify_gpu(tiny, patch_size=2)
    # Pixel (0,0) channels [0,4,8], pixel (0,1) [1,5,9], pixel (1,0) [2,6,10], pixel (1,1) [3,7,11]
    assert patched.shape == (1, 12)
    assert patched[0].tolist() == [0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]

    calls = {"ln": 0}

    def _dummy_ln(x: Any) -> Any:
        calls["ln"] += 1
        return x * 0.5

    fake_vit = SimpleNamespace(
        vision_model=SimpleNamespace(post_layernorm=_dummy_ln),
        forward=lambda x: x + 2.0,
    )
    fake_pipe = SimpleNamespace(bagel=SimpleNamespace(vit_model=fake_vit))
    _patch_vllm_omni_bagel_vit(fake_pipe)
    _patch_vllm_omni_bagel_vit(fake_pipe)  # idempotent: must NOT apply post_layernorm twice
    assert float(fake_vit.forward(torch.tensor(4.0)).item()) == 3.0
    assert calls["ln"] == 1


def test_lse_merge_transposed_noncontiguous_and_packed_varlen_dispatch() -> None:
    torch = pytest.importorskip("torch")
    from morphserve.kernels.cfg_prefix_attn import (
        _merge_two_lse_states,
        _run_packed_varlen_noncausal_cfg,
        _supports_packed_varlen_attn,
    )

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(77)
    m_tot, h_q, d = 32, 8, 64
    o_a = torch.randn((m_tot, h_q, d), device=device, dtype=dtype)
    o_b = torch.randn((m_tot, h_q, d), device=device, dtype=dtype)
    lse_a_mh = torch.randn((m_tot, h_q), device=device, dtype=torch.float32)
    lse_b_mh = torch.randn((m_tot, h_q), device=device, dtype=torch.float32)

    # Non-contiguous sliced (H_q, M) layout matching FA2 varlen Stage-2 LSE output.
    lse_a_hm = lse_a_mh.transpose(0, 1).contiguous()
    lse_b_wide = torch.randn((h_q, m_tot + 16), device=device, dtype=torch.float32)
    lse_b_wide[:, :m_tot] = lse_b_mh.transpose(0, 1)
    lse_b_hm_slice = lse_b_wide[:, :m_tot]
    assert not lse_b_hm_slice.is_contiguous()

    ln2 = 0.6931471805599453
    ref = _merge_two_lse_states(o_a, lse_a_mh * ln2, o_b, lse_b_mh * ln2)
    got_out = o_b.clone()
    got = _merge_two_lse_states(
        o_a,
        lse_a_hm,
        o_b,
        lse_b_hm_slice,
        out=got_out,
        lse_transposed=True,
        lse_scale=ln2,
    )
    assert got.data_ptr() == got_out.data_ptr()
    atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(got.float(), ref.float(), atol=atol, rtol=1e-4)

    # `_supports_packed_varlen_attn` rejects plain callables and accepts vLLM-Omni-style packed impls.
    assert _supports_packed_varlen_attn(None) is False
    assert _supports_packed_varlen_attn(lambda *a, **kw: None) is False

    seen_meta: dict[str, Any] = {}

    class _FakePackedAttn:
        def __init__(self) -> None:
            self.attention = SimpleNamespace(_forward_varlen_packed=lambda *a, **kw: None)

        def __call__(self, q: Any, k: Any, v: Any, meta: Any) -> Any:
            seen_meta["q_shape"] = tuple(q.shape)
            seen_meta["k_shape"] = tuple(k.shape)
            seen_meta["extra"] = dict(meta.extra)
            return q * 2.0

    fake_attn = _FakePackedAttn()
    assert _supports_packed_varlen_attn(fake_attn) is True

    q_list = [torch.randn((4, 8, 64), device=device, dtype=dtype) for _ in range(3)]
    k_loc = [torch.randn((4, 4, 64), device=device, dtype=dtype) for _ in range(3)]
    v_loc = [torch.randn((4, 4, 64), device=device, dtype=dtype) for _ in range(3)]
    k_pre = torch.randn((10, 4, 64), device=device, dtype=dtype)
    v_pre = torch.randn((10, 4, 64), device=device, dtype=dtype)
    k_suf = [torch.randn((2, 4, 64), device=device, dtype=dtype), None, torch.randn((3, 4, 64), device=device, dtype=dtype)]
    v_suf = [torch.randn((2, 4, 64), device=device, dtype=dtype), None, torch.randn((3, 4, 64), device=device, dtype=dtype)]
    outs = _run_packed_varlen_noncausal_cfg(
        q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf, fake_attn
    )
    if outs is not None:
        assert len(outs) == 3
        assert seen_meta["q_shape"] == (1, 12, 8, 64)
        assert seen_meta["k_shape"] == (1, (10 + 2 + 4) + (10 + 4) + (3 + 4), 4, 64)
        assert seen_meta["extra"]["cu_seqlens_q"].tolist() == [0, 4, 8, 12]
        assert seen_meta["extra"]["cu_seqlens_k"].tolist() == [0, 16, 30, 37]
        assert seen_meta["extra"]["max_seqlen_q"] == 4
        assert seen_meta["extra"]["max_seqlen_k"] == 16
        for b in range(3):
            assert torch.allclose(outs[b], q_list[b] * 2.0)


def test_cfg_prefix_attn_dtype_cache_hq8_probe_neginf_lse_3d_and_missing_meta_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workstream 3 regressions for `cfg_prefix_attn.py`:
    1) `_FA2_BACKEND_CACHE` keys separate `dtype`;
    2) `h_q == 8` probe succeeds for both `(M, H_q)` and `(H_q, M)` LSE layouts;
    3) `-inf` LSE merge outputs finite `0.0` (never `NaN`);
    4) 3D `(B, H_q, max_q)` / `(B, max_q, H_q)` LSE normalization handles `num_b > 1`;
    5) Missing `attn_meta_factory` never passes unmasked zero-padded K/V into `attn_noncausal`."""
    import sys
    import types

    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from morphserve.kernels import cfg_prefix_attn as cpa

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # 1 & 2. `dtype`-keyed cache + `h_q == 8` probe acceptance for both LSE layouts.
    def _make_fake_fa2(*, transposed_lse: bool, allowed_dtypes: set[Any]):
        def _fn(
            q: Any,
            k: Any,
            v: Any,
            *,
            cu_seqlens_q: Any,
            cu_seqlens_k: Any,
            max_seqlen_q: int,
            max_seqlen_k: int,
            softmax_scale: float,
            causal: bool = False,
            return_softmax_lse: bool = False,
        ) -> Any:
            _ = (cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal)
            if q.dtype not in allowed_dtypes:
                raise RuntimeError(f"unsupported dtype {q.dtype}")
            g = q.shape[1] // k.shape[1]
            kf = k.float().repeat_interleave(g, dim=1) if g > 1 else k.float()
            vf = v.float().repeat_interleave(g, dim=1) if g > 1 else v.float()
            scores = torch.einsum("qhd,khd->hqk", q.float(), kf) * float(softmax_scale)
            lse_hm = torch.logsumexp(scores, dim=-1).contiguous()
            lse = lse_hm if transposed_lse else lse_hm.transpose(0, 1).contiguous()
            out = torch.einsum("hqk,khd->qhd", F.softmax(scores, dim=-1), vf).to(q.dtype).contiguous()
            return (out, lse) if return_softmax_lse else out

        return _fn

    mod_nont = types.ModuleType("_fake_fa2_hq8_nont")
    mod_nont.flash_attn_varlen_func = _make_fake_fa2(transposed_lse=False, allowed_dtypes={torch.float32})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_fa2_hq8_nont", mod_nont)

    mod_t = types.ModuleType("_fake_fa2_hq8_t")
    mod_t.flash_attn_varlen_func = _make_fake_fa2(transposed_lse=True, allowed_dtypes={torch.float32, torch.bfloat16})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_fake_fa2_hq8_t", mod_t)

    prev_hooks = cpa.register_attn_kernel_hooks(
        attn_meta_factory=cpa._ATTN_KERNEL_HOOKS.attn_meta_factory,
        fa2_module_names=("_fake_fa2_hq8_nont",),
    )
    try:
        # `h_q == 8` with non-transposed `(M, H_q)` LSE must pass (previously rejected due to `m_test == 8 == h_q`).
        ent_f32 = cpa._probe_fa2_backend(torch.device("cpu"), torch.float32, 8, 4, 16)
        assert ent_f32[0] == "vllm_varlen"
        assert ent_f32[3] is False
        # Distinct dtype (`bfloat16`) must NOT hit the `float32` cache entry!
        ent_bf16 = cpa._probe_fa2_backend(torch.device("cpu"), torch.bfloat16, 8, 4, 16)
        assert ent_bf16[0] == "none"
        assert (torch.device("cpu"), torch.float32, 8, 4, 16) in cpa._FA2_BACKEND_CACHE
        assert (torch.device("cpu"), torch.bfloat16, 8, 4, 16) in cpa._FA2_BACKEND_CACHE

        # Transposed `(H_q, M)` layout with `h_q == 8` also succeeds cleanly.
        cpa.register_attn_kernel_hooks(
            attn_meta_factory=prev_hooks.attn_meta_factory,
            fa2_module_names=("_fake_fa2_hq8_t",),
        )
        ent_t = cpa._probe_fa2_backend(torch.device("cpu"), torch.float32, 8, 4, 16)
        assert ent_t[0] == "vllm_varlen"
        assert ent_t[3] is True

        # Direct `_verify_fa2_candidate` when `h_q == m_test == 8` succeeds for both layouts.
        torch.manual_seed(11)
        out_ref = torch.randn((8, 8, 16), dtype=torch.float32)
        lse_ref = torch.randn((8, 8), dtype=torch.float32)
        assert cpa._verify_fa2_candidate((out_ref, lse_ref), out_ref, lse_ref, 8, 8, (1.0,), "vllm_varlen", object(), "nt") is not None
        assert cpa._verify_fa2_candidate((out_ref, lse_ref.transpose(0, 1).contiguous()), out_ref, lse_ref, 8, 8, (1.0,), "vllm_varlen", object(), "t") is not None
    finally:
        cpa.register_attn_kernel_hooks(
            attn_meta_factory=prev_hooks.attn_meta_factory,
            fa2_module_names=prev_hooks.fa2_module_names,
        )

    # 3. `-inf` LSE merge outputs finite `0.0` (zero `NaN`s) on CPU and CUDA/Triton.
    o_a = torch.randn((6, 8, 64), device=device, dtype=torch.float32)
    o_b = torch.randn((6, 8, 64), device=device, dtype=torch.float32)
    lse_a = torch.full((6, 8), float("-inf"), device=device, dtype=torch.float32)
    lse_b = torch.full((6, 8), float("-inf"), device=device, dtype=torch.float32)
    lse_a[0] = 1.5  # Row 0 valid in A only -> must equal o_a[0]
    lse_b[1] = 2.0  # Row 1 valid in B only -> must equal o_b[1]
    merged = cpa._merge_two_lse_states(o_a, lse_a, o_b, lse_b)
    assert torch.isfinite(merged).all()
    assert torch.allclose(merged[0], o_a[0], atol=1e-5)
    assert torch.allclose(merged[1], o_b[1], atol=1e-5)
    assert torch.equal(merged[2:], torch.zeros_like(merged[2:]))

    # 4. 3D LSE normalization when `num_b > 1`.
    lse_3d_bhm = torch.randn((3, 8, 5), dtype=torch.float32)
    norm_bhm = cpa._normalize_lse_shape(lse_3d_bhm, total_q=15, h_q=8, lse_transposed=True)
    assert tuple(norm_bhm.shape) == (15, 8)
    assert torch.equal(norm_bhm, lse_3d_bhm.transpose(1, 2).reshape(15, 8))

    lse_3d_bmh = torch.randn((3, 5, 8), dtype=torch.float32)
    norm_bmh = cpa._normalize_lse_shape(lse_3d_bmh, total_q=15, h_q=8, lse_transposed=False)
    assert tuple(norm_bmh.shape) == (15, 8)
    assert torch.equal(norm_bmh, lse_3d_bmh.reshape(15, 8))

    # 5. Missing `attn_meta_factory` skips left-pad direct workspace (zero softmax corruption!).
    torch.manual_seed(99)
    q_list = [torch.randn((6, 4, 32), device=device, dtype=torch.float32) for _ in range(3)]
    k_loc = [torch.randn((4, 4, 32), device=device, dtype=torch.float32) for _ in range(3)]
    v_loc = [torch.randn((4, 4, 32), device=device, dtype=torch.float32) for _ in range(3)]
    k_pre = torch.randn((10, 4, 32), device=device, dtype=torch.float32)
    v_pre = torch.randn((10, 4, 32), device=device, dtype=torch.float32)
    k_suf = [torch.randn((5, 4, 32), device=device, dtype=torch.float32), None, torch.randn((2, 4, 32), device=device, dtype=torch.float32)]
    v_suf = [torch.randn((5, 4, 32), device=device, dtype=torch.float32), None, torch.randn((2, 4, 32), device=device, dtype=torch.float32)]
    sm_scale = 1.0 / math.sqrt(32)

    seen_batch_sizes: list[int] = []

    def _strict_noncausal(q_4d: Any, k_4d: Any, v_4d: Any, meta: Any) -> Any:
        seen_batch_sizes.append(int(q_4d.shape[0]))
        if int(q_4d.shape[0]) > 1 and meta is None:
            raise AssertionError("unmasked batched left-pad must never be invoked when meta is None")
        out = F.scaled_dot_product_attention(
            q_4d.permute(0, 2, 1, 3),
            k_4d.permute(0, 2, 1, 3),
            v_4d.permute(0, 2, 1, 3),
            is_causal=False,
            scale=sm_scale,
        )
        return out.permute(0, 2, 1, 3).contiguous()

    prev_hooks2 = cpa.register_attn_kernel_hooks(attn_meta_factory=None)
    try:
        assert cpa._run_direct_workspace_noncausal_cfg(
            q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf, _strict_noncausal
        ) is None
        got = shared_prefix_cfg_attention(
            q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf,
            sm_scale=sm_scale, attn_noncausal=_strict_noncausal, backend="lossless_varlen",
        )
        ref = shared_prefix_cfg_attention_ref(
            q_list, k_loc, v_loc, k_pre, v_pre, [0, 1], k_suf, v_suf,
            sm_scale=sm_scale, fp32_accum=True,
        )
        assert all(bs == 1 for bs in seen_batch_sizes)
        for b in range(3):
            assert torch.allclose(got[b], ref[b], atol=1e-5, rtol=1e-4)
    finally:
        cpa.register_attn_kernel_hooks(
            attn_meta_factory=prev_hooks2.attn_meta_factory,
            fa2_module_names=prev_hooks2.fa2_module_names,
        )


def test_lecp_cache_cow_hint_verification_mutation_gen_memo_and_vmm_owner_preservation() -> None:
    """Workstream 3 regressions for `lecp_cache.py`:
    1) `cow_hint` rejects layer>0 K divergence and layer 0 V divergence;
    2) `_lecp_memo` invalidates on `mutation_gen` bump even with identical `data_ptr` & `len`;
    3) `_vmm_owner_ref` is preserved on both `shared_prefix` and `branch_suffix` slices;
    4) `ensure_resident()` is called once per cache before layer loops (avoiding 168x `_prepare_read()`)."""
    torch = pytest.importorskip("torch")
    import weakref

    torch.manual_seed(303)
    num_layers = 3

    class _TrackedCache:
        def __init__(self, n: int) -> None:
            self.num_layers = n
            self.key_cache: dict[int, Any] = {l: None for l in range(n)}
            self.value_cache: dict[int, Any] = {l: None for l in range(n)}
            self._cow_shared_prefix_len = 0
            self.mutation_gen = 0
            self.ensure_calls = 0

        def ensure_resident(self) -> bool:
            self.ensure_calls += 1
            return False

    # 1a. `cow_hint` must reject divergence on layer > 0 K even when layer 0 K shares storage pointer.
    ca, cb = _TrackedCache(num_layers), _TrackedCache(num_layers)
    k0_shared = torch.randn(40, 2, 16)
    v0_shared = torch.randn(40, 2, 16)
    ca.key_cache[0] = cb.key_cache[0] = k0_shared
    ca.value_cache[0] = cb.value_cache[0] = v0_shared
    for l in range(1, num_layers):
        ca.key_cache[l] = torch.randn(40, 2, 16)
        cb.key_cache[l] = ca.key_cache[l].clone()
        ca.value_cache[l] = torch.randn(40, 2, 16)
        cb.value_cache[l] = ca.value_cache[l].clone()
    # Diverge token 5 on layer 2 K while claiming `_cow_shared_prefix_len = 40`
    cb.key_cache[2][5].add_(50.0)
    cb._cow_shared_prefix_len = 40
    assert detect_lecp_prefix_len(ca, cb) == 5

    # 1b. `cow_hint` must reject layer 0 V divergence even when layer 0 K shares storage pointer.
    cb.key_cache[2][5].copy_(ca.key_cache[2][5])
    cb.value_cache[0] = v0_shared.clone()
    cb.value_cache[0][7].add_(50.0)
    assert detect_lecp_prefix_len(ca, cb) == 7

    # 2, 3, 4. `mutation_gen` invalidates `_lecp_memo` with identical `data_ptr` & `len`,
    # `_vmm_owner_ref` is preserved on slices, and `ensure_resident` is invoked once per cache.
    SharedPrefixCache.clear_memo()
    class _WeakOwner:
        def __init__(self, tag: str) -> None:
            self.tag = tag

    owner_sentinel = _WeakOwner("vmm_owner")
    owner_ref = weakref.ref(owner_sentinel)
    c0, c1 = _TrackedCache(num_layers), _TrackedCache(num_layers)
    for l in range(num_layers):
        k_base = torch.randn(48, 2, 16)
        v_base = torch.randn(48, 2, 16)
        k_base._vmm_owner_ref = owner_ref
        v_base._vmm_owner_ref = owner_ref
        k_alt = k_base[:40].clone()
        v_alt = v_base[:40].clone()
        k_alt._vmm_owner_ref = owner_ref
        v_alt._vmm_owner_ref = owner_ref
        c0.key_cache[l], c0.value_cache[l] = k_base, v_base
        c1.key_cache[l], c1.value_cache[l] = k_alt, v_alt

    c0.ensure_calls = c1.ensure_calls = 0
    sp1 = SharedPrefixCache.from_branch_caches([c0, c1], min_shared_tokens=32)
    assert sp1.shared_prefix_len == 40
    assert sp1.shared_branch_ids == [0, 1]
    assert getattr(sp1.shared_prefix_k[0], "_vmm_owner_ref", None) is owner_ref
    assert getattr(sp1.shared_prefix_v[2], "_vmm_owner_ref", None) is owner_ref
    assert getattr(sp1.branch_suffix_k[0][0], "_vmm_owner_ref", None) is owner_ref
    assert getattr(sp1.branch_suffix_v[0][2], "_vmm_owner_ref", None) is owner_ref
    # Repeat hit uses memo and only calls `ensure_resident` once per cache!
    c0.ensure_calls = c1.ensure_calls = 0
    sp_hit = SharedPrefixCache.from_branch_caches([c0, c1], min_shared_tokens=32)
    assert sp_hit.shared_prefix_len == 40
    assert c0.ensure_calls == 1 and c1.ensure_calls == 1

    # In-place mutation preserving exact `data_ptr` and `len`, plus `mutation_gen` bump -> MUST recompute without `clear_memo()`!
    ptr_before = c1.key_cache[0].data_ptr()
    c1.key_cache[0][3].add_(99.0)
    assert c1.key_cache[0].data_ptr() == ptr_before
    c1.mutation_gen += 1
    sp2 = SharedPrefixCache.from_branch_caches([c0, c1], min_shared_tokens=32)
    assert sp2.shared_prefix_len == 0
    assert sp2.shared_branch_ids == []


def test_gpu_loopback_lru_eviction_parameterless_vae_vit_typeerror_and_rng_isolation() -> None:
    """Workstream 3 regressions for `gpu_loopback.py` and `batch_invariant_gemm.py`."""
    torch = pytest.importorskip("torch")
    from morphserve.kernels import clear_loopback_caches
    from morphserve.kernels import gpu_loopback as gl
    from morphserve.kernels.batch_invariant_gemm import apply_batch_invariant_mlp

    # 1. Bounded LRU eviction (max 32) + `clear_loopback_caches()`
    clear_loopback_caches()
    cpu_dev = torch.device("cpu")
    for idx in range(40):
        gl._get_pil_bicubic_weights(32 + idx, 16, cpu_dev)
        gl._get_tv_bicubic_u8_spec(32 + idx, 16, cpu_dev)
    assert len(gl._PIL_BICUBIC_WEIGHT_CACHE) == gl._LOOPBACK_CACHE_MAX_ENTRIES == 32
    assert len(gl._TV_BICUBIC_U8_CACHE) == gl._LOOPBACK_CACHE_MAX_ENTRIES == 32
    assert (cpu_dev, 32, 16) not in gl._PIL_BICUBIC_WEIGHT_CACHE
    assert (cpu_dev, 71, 16) in gl._PIL_BICUBIC_WEIGHT_CACHE
    clear_loopback_caches()
    assert len(gl._PIL_BICUBIC_WEIGHT_CACHE) == 0
    assert len(gl._TV_BICUBIC_U8_CACHE) == 0

    # 2. Parameterless mock VAE in `decode_latent_to_u8_gpu` (no `StopIteration`)
    class _ParamlessVae:
        def parameters(self):
            return iter(())

        def decode(self, lat: Any) -> Any:
            return torch.zeros((1, 3, 16, 16), device=lat.device, dtype=lat.dtype)

    bagel_stub = SimpleNamespace(latent_downsample=16, latent_patch_size=2, latent_channel=4)
    u8 = decode_latent_to_u8_gpu(bagel_stub, _ParamlessVae(), torch.zeros((1, 16), dtype=torch.float16), (16, 16))
    assert tuple(u8.shape) == (3, 16, 16) and u8.dtype == torch.uint8

    # 3. `_vit_preprocess_u8_gpu` raises `TypeError` (not `UnboundLocalError`) when fast processor rejects all kwargs
    class BaseImageProcessorFast:
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise TypeError("unsupported signature")

    with pytest.raises(TypeError, match="rejected all fast GPU preprocessing signatures"):
        gl._vit_preprocess_u8_gpu(torch.zeros((3, 16, 16), dtype=torch.uint8), BaseImageProcessorFast())

    # 4. `update_context_from_u8_gpu` isolates RNG mutation via `fork_rng`
    torch.manual_seed(4242)
    expected_next = torch.randn(4)
    torch.manual_seed(4242)
    fake_bagel = SimpleNamespace(
        latent_downsample=16,
        latent_patch_size=2,
        latent_channel=4,
        max_latent_size=64,
        vit_patch_size=14,
        vit_max_num_patch_per_side=70,
        get_flattened_position_ids=lambda h, w, s, max_num_patches_per_side: torch.arange((h // s) * (w // s)),
        forward_cache_update_vae=lambda _vae, pkv, **kw: pkv,
    )
    fake_pipe = SimpleNamespace(
        bagel=fake_bagel,
        vae=_ParamlessVae(),
        image_processor=None,
        new_token_ids={"start_of_image": 1, "end_of_image": 2},
        device=torch.device("cpu"),
        od_config=SimpleNamespace(dtype=torch.float32),
    )
    gl.update_context_from_u8_gpu(
        fake_pipe,
        {"past_key_values": {}, "kv_lens": [0], "ropes": [0]},
        torch.zeros((3, 16, 16), dtype=torch.uint8),
        update_vae=True,
        update_vit=False,
    )
    got_next = torch.randn(4)
    assert torch.equal(got_next, expected_next)

    # 5. `apply_batch_invariant_mlp` preserves non-None bias when `skip_bias_add=True`!
    torch.manual_seed(17)
    x = torch.randn((3, 16), dtype=torch.float32)
    w_gu = torch.randn((32, 16), dtype=torch.float32)
    b_gu = torch.full((32,), 0.75, dtype=torch.float32)
    w_dn = torch.randn((16, 16), dtype=torch.float32)
    b_dn = torch.full((16,), -1.25, dtype=torch.float32)

    def _silu_mul(t: Any) -> Any:
        g, u = t.chunk(2, dim=-1)
        return torch.nn.functional.silu(g) * u

    mlp_skip = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=w_gu, bias=b_gu, tp_size=1, skip_bias_add=True),
        down_proj=SimpleNamespace(weight=w_dn, bias=b_dn, tp_size=1, skip_bias_add=True),
        act_fn=_silu_mul,
    )
    mlp_normal = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=w_gu, bias=b_gu, tp_size=1, skip_bias_add=False),
        down_proj=SimpleNamespace(weight=w_dn, bias=b_dn, tp_size=1, skip_bias_add=False),
        act_fn=_silu_mul,
    )
    out_skip = apply_batch_invariant_mlp(mlp_skip, x)
    out_normal = apply_batch_invariant_mlp(mlp_normal, x)
    assert torch.allclose(out_skip, out_normal, atol=1e-5)
