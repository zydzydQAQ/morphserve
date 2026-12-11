"""E2: Zero-CPU GPU In-Place VAE -> uint8 -> PIL/TorchVision-Exact Bicubic Resize -> ViT/VAE Loopback."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any

_CACHE_MAX = 32
_CACHE_LOCK = threading.RLock()
_PIL_WEIGHT_CACHE: OrderedDict[tuple[Any, int, int], Any] = OrderedDict()
_PIL_BITS = 22
_PIL_SCALE = float(1 << _PIL_BITS)
_PIL_HALF = float(1 << (_PIL_BITS - 1))
_PIL_INV = 1.0 / _PIL_SCALE


def patchify_gpu(imgs: Any, patch_size: int) -> Any:
    """Patchify `[3, H, W]` or `[N, 3, H, W]` image tensor into `[num_patches, 3*p*p]` on GPU."""
    import torch

    is_batch = imgs.ndim == 4
    if not is_batch:
        imgs = imgs.unsqueeze(0)
    x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // patch_size, patch_size, imgs.shape[3] // patch_size, patch_size)
    x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * patch_size * patch_size)
    return x if is_batch else x.squeeze(0)


def decode_latent_to_u8_gpu(bagel: Any, vae: Any, latent: Any, image_shape: tuple[int, int]) -> Any:
    """Decode DiT latent to GPU `[3, H, W]` uint8 bit-exact to CPU `BagelPipeline`."""
    import torch

    h_px, w_px = int(image_shape[0]), int(image_shape[1])
    h, w = h_px // bagel.latent_downsample, w_px // bagel.latent_downsample
    p, c = bagel.latent_patch_size, bagel.latent_channel
    first_p = next(vae.parameters(), None) if callable(getattr(vae, "parameters", None)) else None
    dtype = first_p.dtype if first_p is not None else latent.dtype
    dev = first_p.device if (first_p is not None and getattr(first_p.device, "type", None) != "meta") else latent.device
    lat = torch.einsum("nhwpqc->nchpwq", latent.reshape(1, h, w, p, p, c)).reshape(1, c, h * p, w * p).to(device=dev, dtype=dtype)
    return ((vae.decode(lat) * 0.5 + 0.5).clamp(0.0, 1.0)[0] * 255.0).to(torch.uint8)


def _pil_bicubic_weights_np(in_size: int, out_size: int) -> Any:
    """Exact Pillow `Image.BICUBIC` 22-bit fixed-point 1D Catmull-Rom weight matrix in float64."""
    import numpy as np

    scale = in_size / out_size
    fscale = max(1.0, scale)
    support = 2.0 * fscale
    w = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = (i + 0.5) * scale
        xmin, xmax = max(0, int(center - support + 0.5)), min(in_size, int(center + support + 0.5))
        x = np.abs((np.arange(xmin, xmax, dtype=np.float64) + 0.5 - center) / fscale)
        k = np.where(x < 1.0, 1.5 * x**3 - 2.5 * x**2 + 1.0, np.where(x < 2.0, -0.5 * x**3 + 2.5 * x**2 - 4.0 * x + 2.0, 0.0))
        s = k.sum()
        if s != 0.0:
            k /= s
        w[i, xmin:xmax] = np.where(k < 0.0, np.trunc(k * _PIL_SCALE - 0.5), np.trunc(k * _PIL_SCALE + 0.5))
    return w


def _get_pil_weights(in_size: int, out_size: int, device: Any) -> Any:
    key = (device, int(in_size), int(out_size))
    with _CACHE_LOCK:
        if key in _PIL_WEIGHT_CACHE:
            _PIL_WEIGHT_CACHE.move_to_end(key)
            return _PIL_WEIGHT_CACHE[key]
    import torch

    w = torch.from_numpy(_pil_bicubic_weights_np(in_size, out_size)).to(device=device, dtype=torch.float64)
    with _CACHE_LOCK:
        _PIL_WEIGHT_CACHE[key] = w
        while len(_PIL_WEIGHT_CACHE) > _CACHE_MAX:
            _PIL_WEIGHT_CACHE.popitem(last=False)
    return w


def pil_bicubic_resize_gpu(img_f32: Any, target_h: int, target_w: int) -> Any:
    """Bit-exact Pillow `Image.BICUBIC` separable resize on GPU (`[3, H, W] -> [3, target_h, target_w]`)."""
    import torch

    out_dtype = img_f32.dtype if img_f32.is_floating_point() else torch.float32
    _, in_h, in_w = img_f32.shape
    if target_w == in_w and target_h == in_h:
        return img_f32.to(out_dtype)
    x = torch.floor(img_f32.to(torch.float64) + 0.5).clamp(0.0, 255.0)
    if target_w != in_w:
        x = torch.floor((torch.matmul(x, _get_pil_weights(in_w, target_w, x.device).t()) + _PIL_HALF) * _PIL_INV).clamp(0.0, 255.0)
    if target_h != in_h:
        x = torch.floor((torch.matmul(_get_pil_weights(in_h, target_h, x.device), x) + _PIL_HALF) * _PIL_INV).clamp(0.0, 255.0)
    return x.to(out_dtype)


def _stride_align_u8_gpu(img_u8: Any, stride: int, max_img_size: int) -> Any:
    import torch

    _, h, w = img_u8.shape
    scale = max(min(max_img_size / max(w, h), 1.0), min(256, max_img_size) / min(w, h))
    new_w = min(max_img_size, max(stride, int(round(w * scale / stride) * stride)))
    new_h = min(max_img_size, max(stride, int(round(h * scale / stride) * stride)))
    return img_u8 if (new_w == w and new_h == h) else pil_bicubic_resize_gpu(img_u8.to(torch.float32), new_h, new_w).to(torch.uint8)


def prepare_vae_images_gpu(
    bagel: Any, u8_images: list[Any], curr_kvlens: list[int], curr_rope: list[int], new_token_ids: dict[str, int], timestep: int = 0
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Build `forward_cache_update_vae` inputs 100% in GPU HBM."""
    import torch

    device = u8_images[0].device
    stride, max_img_size = int(bagel.latent_downsample), int(bagel.max_latent_size * bagel.latent_downsample)
    shapes, vae_pos, vae_idx, txt_ids, txt_idx, seqlens, pos_ids, imgs, newlens, new_rope = [], [], [], [], [], [], [], [], [], []
    cur = 0
    for img_u8, kvlen, pos_id in zip(u8_images, curr_kvlens, curr_rope):
        txt_ids.append(new_token_ids["start_of_image"])
        txt_idx.append(cur)
        cur += 1
        aligned = _stride_align_u8_gpu(img_u8, stride=stride, max_img_size=max_img_size)
        img_t = (aligned.to(torch.float64) / 127.5).to(torch.float32) - 1.0
        imgs.append(img_t)
        h_px, w_px = int(img_t.shape[1]), int(img_t.shape[2])
        vae_pos.append(bagel.get_flattened_position_ids(h_px, w_px, stride, max_num_patches_per_side=bagel.max_latent_size).to(device))
        h, w = h_px // stride, w_px // stride
        shapes.append((h, w))
        n_tok = w * h
        vae_idx.extend(range(cur, cur + n_tok))
        cur += n_tok
        txt_ids.append(new_token_ids["end_of_image"])
        txt_idx.append(cur)
        cur += 1
        pos_ids.extend([pos_id] * (n_tok + 2))
        seqlens.append(n_tok + 2)
        newlens.append(kvlen + n_tok + 2)
        new_rope.append(pos_id + 1)

    if len(imgs) == 1:
        padded = imgs[0].unsqueeze(0)
    else:
        padded = torch.zeros((len(imgs), 3, max(int(t.shape[1]) for t in imgs), max(int(t.shape[2]) for t in imgs)), dtype=torch.float32, device=device)
        for i, t in enumerate(imgs):
            padded[i, :, : t.shape[1], : t.shape[2]] = t
    return {
        "padded_images": padded,
        "patchified_vae_latent_shapes": shapes,
        "packed_vae_position_ids": torch.cat(vae_pos, dim=0),
        "packed_timesteps": torch.tensor([timestep], device=device),
        "packed_vae_token_indexes": torch.tensor(vae_idx, dtype=torch.long, device=device),
        "packed_text_ids": torch.tensor(txt_ids, dtype=torch.long, device=device),
        "packed_text_indexes": torch.tensor(txt_idx, dtype=torch.long, device=device),
        "packed_position_ids": torch.tensor(pos_ids, dtype=torch.long, device=device),
        "packed_seqlens": torch.tensor(seqlens, dtype=torch.int, device=device),
    }, newlens, new_rope


def prepare_vit_images_gpu(
    bagel: Any, u8_images: list[Any], curr_kvlens: list[int], curr_rope: list[int], new_token_ids: dict[str, int], image_processor: Any = None
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Build `forward_cache_update_vit` inputs 100% in GPU HBM."""
    import torch

    device = u8_images[0].device
    patch_size = int(getattr(bagel, "vit_patch_size", 14))
    max_side = int(getattr(bagel, "vit_max_num_patch_per_side", 70))
    max_img_size = patch_size * max_side
    vit_tokens, vit_pos, vit_seqlens, vit_idx, txt_ids, txt_idx, seqlens, pos_ids, newlens, new_rope = [], [], [], [], [], [], [], [], [], []
    cur = 0
    for img_u8, kvlen, pos_id in zip(u8_images, curr_kvlens, curr_rope):
        txt_ids.append(new_token_ids["start_of_image"])
        txt_idx.append(cur)
        cur += 1
        aligned = _stride_align_u8_gpu(img_u8, stride=patch_size, max_img_size=max_img_size)
        img_f = (aligned.to(torch.float64) / 127.5).to(torch.float32) - 1.0
        if image_processor is not None:
            mean = getattr(image_processor, "image_mean", None)
            std = getattr(image_processor, "image_std", None)
            if mean is not None and std is not None:
                m_t = torch.tensor(mean, dtype=torch.float32, device=device).view(3, 1, 1)
                s_t = torch.tensor(std, dtype=torch.float32, device=device).view(3, 1, 1)
                img_f = ((aligned.to(torch.float64) / 255.0).to(torch.float32) - m_t) / s_t
        h_px, w_px = int(img_f.shape[1]), int(img_f.shape[2])
        patches = patchify_gpu(img_f, patch_size)
        n_tok = int(patches.shape[0])
        vit_tokens.append(patches)
        vit_pos.append(bagel.get_flattened_position_ids(h_px, w_px, patch_size, max_num_patches_per_side=max_side).to(device))
        vit_seqlens.append(n_tok)
        vit_idx.extend(range(cur, cur + n_tok))
        cur += n_tok
        txt_ids.append(new_token_ids["end_of_image"])
        txt_idx.append(cur)
        cur += 1
        pos_ids.extend([pos_id] * (n_tok + 2))
        seqlens.append(n_tok + 2)
        newlens.append(kvlen + n_tok + 2)
        new_rope.append(pos_id + 1)

    return {
        "packed_vit_tokens": torch.cat(vit_tokens, dim=0),
        "packed_vit_position_ids": torch.cat(vit_pos, dim=0),
        "packed_vit_token_indexes": torch.tensor(vit_idx, dtype=torch.long, device=device),
        "vit_token_seqlens": torch.tensor(vit_seqlens, dtype=torch.int, device=device),
        "packed_text_ids": torch.tensor(txt_ids, dtype=torch.long, device=device),
        "packed_text_indexes": torch.tensor(txt_idx, dtype=torch.long, device=device),
        "packed_position_ids": torch.tensor(pos_ids, dtype=torch.long, device=device),
        "packed_seqlens": torch.tensor(seqlens, dtype=torch.int, device=device),
    }, newlens, new_rope
