"""Zero-CPU GPU In-Place VAE -> uint8 -> Resize -> ViT/VAE Loopback (eliminates PIL/PNG round-trip)."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any


def _patchify_gpu(imgs: Any, patch_size: int) -> Any:
    """Exact GPU equivalent of official BAGEL `patchify` (`(N, 3, H, W)` or `(3, H, W)` -> `hwpqc`)."""
    import torch

    is_batch = imgs.ndim == 4
    if not is_batch:
        imgs = imgs.unsqueeze(0)
    x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // patch_size, patch_size, imgs.shape[3] // patch_size, patch_size)
    x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * patch_size * patch_size)
    return x if is_batch else x.squeeze(0)


def decode_latent_to_u8_gpu(bagel: Any, vae: Any, latent: Any, image_shape: tuple[int, int]) -> Any:
    """Decode DiT latent to GPU `[3, H, W]` `uint8` tensor bit-exact to `BagelPipeline._decode_image_from_latent`."""
    import torch

    H, W = int(image_shape[0]), int(image_shape[1])
    h, w, p, c = H // bagel.latent_downsample, W // bagel.latent_downsample, bagel.latent_patch_size, bagel.latent_channel
    params_fn = getattr(vae, "parameters", None)
    first_param = next(params_fn(), None) if callable(params_fn) else None
    target_dtype = first_param.dtype if first_param is not None else latent.dtype
    param_dev = getattr(first_param, "device", None) if first_param is not None else None
    target_device = (
        param_dev if (param_dev is not None and getattr(param_dev, "type", None) != "meta") else latent.device
    )
    lat = (
        torch.einsum("nhwpqc->nchpwq", latent.reshape(1, h, w, p, p, c))
        .reshape(1, c, h * p, w * p)
        .to(device=target_device, dtype=target_dtype)
    )
    return ((vae.decode(lat) * 0.5 + 0.5).clamp(0.0, 1.0)[0] * 255.0).to(torch.uint8)


def _stride_align_u8_gpu(img_u8: Any, stride: int, max_img_size: int) -> Any:
    """Exact GPU equivalent of `pipeline_bagel.py:_resize_to_stride`. Zero-op when already stride-aligned."""
    import torch

    _, h, w = img_u8.shape
    scale = max(min(max_img_size / max(w, h), 1.0), min(256, max_img_size) / min(w, h))
    new_w = min(max_img_size, max(stride, int(round(w * scale / stride) * stride)))
    new_h = min(max_img_size, max(stride, int(round(h * scale / stride) * stride)))
    return img_u8 if (new_w == w and new_h == h) else pil_bicubic_resize_gpu(img_u8.to(torch.float32), new_h, new_w).to(torch.uint8)


def prepare_vae_images_gpu(
    bagel: Any, u8_images: list[Any], curr_kvlens: list[int], curr_rope: list[int], new_token_ids: dict[str, int], timestep: int = 0
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Build `forward_cache_update_vae` inputs 100% on GPU (bit-exact to CPU PIL path on native stride sizes)."""
    import torch

    device = u8_images[0].device
    stride, max_img_size = int(bagel.latent_downsample), int(bagel.max_latent_size * bagel.latent_downsample)
    shapes, vae_pos, vae_idx, txt_ids, txt_idx, seqlens, pos_ids, imgs, newlens, new_rope = [], [], [], [], [], [], [], [], [], []
    _curr = 0
    for img_u8, curr_kvlen, curr_pos_id in zip(u8_images, curr_kvlens, curr_rope):
        txt_ids.append(new_token_ids["start_of_image"])
        txt_idx.append(_curr)
        _curr += 1
        aligned = _stride_align_u8_gpu(img_u8, stride=stride, max_img_size=max_img_size)
        # Bit-exact IEEE-754 float32 match (0 ULP diff across 0..255) to CPU `arr.float() / 127.5 - 1.0`
        img_t = (aligned.to(torch.float64) / 127.5).to(torch.float32) - 1.0
        imgs.append(img_t)
        H, W = int(img_t.shape[1]), int(img_t.shape[2])
        vae_pos.append(bagel.get_flattened_position_ids(H, W, stride, max_num_patches_per_side=bagel.max_latent_size).to(device))
        h, w = H // stride, W // stride
        shapes.append((h, w))
        n_tok = w * h
        vae_idx.extend(range(_curr, _curr + n_tok))
        _curr += n_tok
        txt_ids.append(new_token_ids["end_of_image"])
        txt_idx.append(_curr)
        _curr += 1
        pos_ids.extend([curr_pos_id] * (n_tok + 2))
        seqlens.append(n_tok + 2)
        newlens.append(curr_kvlen + n_tok + 2)
        new_rope.append(curr_pos_id + 1)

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


def _extract_target_hw(size_cfg: Any, h: int, w: int) -> tuple[int, int]:
    if size_cfg is None:
        return h, w
    if isinstance(size_cfg, int):
        return int(size_cfg), int(size_cfg)
    gv = (lambda k: size_cfg.get(k)) if isinstance(size_cfg, dict) else (lambda k: getattr(size_cfg, k, None))
    th, tw = gv("height"), gv("width")
    if th is not None and tw is not None:
        return int(th), int(tw)
    se = gv("shortest_edge")
    if se is not None:
        s = int(se)
        return (s, int(round(w * s / h))) if h <= w else (int(round(h * s / w)), s)
    return h, w


_LOOPBACK_CACHE_MAX_ENTRIES = 32
_LOOPBACK_CACHE_LOCK = threading.RLock()
_PIL_BICUBIC_WEIGHT_CACHE: OrderedDict[tuple[Any, int, int], Any] = OrderedDict()
_TV_BICUBIC_U8_CACHE: OrderedDict[tuple[Any, int, int], tuple[Any, float, float]] = OrderedDict()
_PIL_BICUBIC_FIXED_BITS = 22
_PIL_BICUBIC_FIXED_SCALE = float(1 << _PIL_BICUBIC_FIXED_BITS)
_PIL_BICUBIC_HALF_BIAS = float(1 << (_PIL_BICUBIC_FIXED_BITS - 1))
_PIL_BICUBIC_INV_SCALE = 1.0 / _PIL_BICUBIC_FIXED_SCALE


def clear_loopback_caches() -> None:
    """Evict all cached PIL/torchvision bicubic resize weight matrices."""
    with _LOOPBACK_CACHE_LOCK:
        _PIL_BICUBIC_WEIGHT_CACHE.clear()
        _TV_BICUBIC_U8_CACHE.clear()


def _compute_pil_bicubic_weights_np(in_size: int, out_size: int) -> Any:
    """Compute exact Pillow `Image.BICUBIC` 22-bit fixed-point 1D weight matrix `[out_size, in_size]` in float64."""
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
        w[i, xmin:xmax] = np.where(k < 0.0, np.trunc(k * _PIL_BICUBIC_FIXED_SCALE - 0.5), np.trunc(k * _PIL_BICUBIC_FIXED_SCALE + 0.5))
    return w


def pil_bicubic_resize_np(img_chw_f32: Any, target_h: int, target_w: int) -> Any:
    """Torch-free NumPy reference of `pil_bicubic_resize_gpu` (`[3, H, W] -> [3, target_h, target_w]`, bit-exact to PIL)."""
    import numpy as np

    _, in_h, in_w = img_chw_f32.shape
    x = np.clip(np.floor(img_chw_f32.astype(np.float64, copy=False) + 0.5), 0.0, 255.0)
    if target_w != in_w:
        x = np.clip(np.floor((np.matmul(x, _compute_pil_bicubic_weights_np(in_w, target_w).T) + _PIL_BICUBIC_HALF_BIAS) * _PIL_BICUBIC_INV_SCALE), 0.0, 255.0)
    if target_h != in_h:
        x = np.clip(np.floor((np.matmul(_compute_pil_bicubic_weights_np(in_h, target_h), x) + _PIL_BICUBIC_HALF_BIAS) * _PIL_BICUBIC_INV_SCALE), 0.0, 255.0)
    return x.astype(np.float32)


def _get_pil_bicubic_weights(in_size: int, out_size: int, device: Any) -> Any:
    key = (device, int(in_size), int(out_size))
    with _LOOPBACK_CACHE_LOCK:
        cached = _PIL_BICUBIC_WEIGHT_CACHE.get(key)
        if cached is not None:
            _PIL_BICUBIC_WEIGHT_CACHE.move_to_end(key)
            return cached
    import torch

    w = torch.from_numpy(_compute_pil_bicubic_weights_np(in_size, out_size)).to(device=device, dtype=torch.float64)
    with _LOOPBACK_CACHE_LOCK:
        _PIL_BICUBIC_WEIGHT_CACHE[key] = w
        _PIL_BICUBIC_WEIGHT_CACHE.move_to_end(key)
        while len(_PIL_BICUBIC_WEIGHT_CACHE) > _LOOPBACK_CACHE_MAX_ENTRIES:
            _PIL_BICUBIC_WEIGHT_CACHE.popitem(last=False)
    return w


def pil_bicubic_resize_gpu(img_f32: Any, target_h: int, target_w: int) -> Any:
    """100% bit-exact Pillow `Image.BICUBIC` separable resize on GPU `[3, H, W] -> [3, target_h, target_w]`."""
    import torch

    out_dtype = img_f32.dtype if img_f32.is_floating_point() else torch.float32
    _, in_h, in_w = img_f32.shape
    if target_w == in_w and target_h == in_h:
        return img_f32.to(out_dtype)
    x = torch.floor(img_f32.to(torch.float64) + 0.5).clamp(0.0, 255.0)
    if target_w != in_w:
        x = torch.floor((torch.matmul(x, _get_pil_bicubic_weights(in_w, target_w, x.device).t()) + _PIL_BICUBIC_HALF_BIAS) * _PIL_BICUBIC_INV_SCALE).clamp(0.0, 255.0)
    if target_h != in_h:
        x = torch.floor((torch.matmul(_get_pil_bicubic_weights(in_h, target_h, x.device), x) + _PIL_BICUBIC_HALF_BIAS) * _PIL_BICUBIC_INV_SCALE).clamp(0.0, 255.0)
    return x.to(out_dtype)


def _compute_tv_bicubic_u8_spec_np(in_size: int, out_size: int) -> tuple[Any, float, float]:
    """Compute exact PyTorch `UpSampleKernel.cpp` `uint8` antialiased bicubic `int16_t` 1D weight matrix."""
    import numpy as np

    scale = in_size / out_size
    support, invscale = (2.0 * scale, 1.0 / scale) if scale >= 1.0 else (2.0, 1.0)
    rows, wt_max = [], 0.0
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xsize = min(int(center + support + 0.5) - xmin, in_size - xmin)
        x = np.abs((np.arange(xmin, xmin + xsize, dtype=np.float64) - center + 0.5) * invscale)
        k = np.where(x < 1.0, ((1.5 * x - 2.5) * x) * x + 1.0, np.where(x < 2.0, ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0, 0.0))
        s = k.sum()
        if s != 0.0:
            k = k / s
        if k.size > 0:
            wt_max = max(wt_max, float(np.max(np.abs(k))))
        rows.append((i, xmin, xsize, k))
    bits = 22
    while bits > 8 and wt_max * float(1 << bits) >= 32767.5:
        bits -= 1
    f_scale = float(1 << bits)
    w = np.zeros((out_size, in_size), dtype=np.float64)
    for i, xmin, xsize, k in rows:
        w[i, xmin : xmin + xsize] = np.where(k < 0.0, np.trunc(k * f_scale - 0.5), np.trunc(k * f_scale + 0.5))
    return w, float(1 << (bits - 1)), 1.0 / f_scale


def _get_tv_bicubic_u8_spec(in_size: int, out_size: int, device: Any) -> tuple[Any, float, float]:
    key = (device, int(in_size), int(out_size))
    with _LOOPBACK_CACHE_LOCK:
        cached = _TV_BICUBIC_U8_CACHE.get(key)
        if cached is not None:
            _TV_BICUBIC_U8_CACHE.move_to_end(key)
            return cached
    import torch

    w_np, bias, inv_s = _compute_tv_bicubic_u8_spec_np(in_size, out_size)
    spec = (torch.from_numpy(w_np).to(device=device, dtype=torch.float64), bias, inv_s)
    with _LOOPBACK_CACHE_LOCK:
        _TV_BICUBIC_U8_CACHE[key] = spec
        _TV_BICUBIC_U8_CACHE.move_to_end(key)
        while len(_TV_BICUBIC_U8_CACHE) > _LOOPBACK_CACHE_MAX_ENTRIES:
            _TV_BICUBIC_U8_CACHE.popitem(last=False)
    return spec


def tv_bicubic_u8_resize_gpu(img_u8: Any, target_h: int, target_w: int) -> Any:
    """100% bit-exact GPU replica of CPU `torchvision.transforms.v2.functional.resize(u8, BICUBIC, antialias=True)`."""
    import torch

    _, in_h, in_w = img_u8.shape
    if target_w == in_w and target_h == in_h:
        return img_u8.to(torch.uint8)
    x = img_u8.to(torch.float64)
    if target_w != in_w:
        w_w, bias_w, inv_w = _get_tv_bicubic_u8_spec(in_w, target_w, x.device)
        x = torch.floor((torch.matmul(x, w_w.t()) + bias_w) * inv_w).clamp(0.0, 255.0)
    if target_h != in_h:
        w_h, bias_h, inv_h = _get_tv_bicubic_u8_spec(in_h, target_h, x.device)
        x = torch.floor((torch.matmul(w_h, x) + bias_h) * inv_h).clamp(0.0, 255.0)
    return x.to(torch.uint8)


def _vit_preprocess_u8_gpu(img_u8: Any, image_processor: Any) -> Any:
    import torch
    import torch.nn.functional as F

    device = img_u8.device
    cfg = image_processor.to_dict() if hasattr(image_processor, "to_dict") else {}
    do_resize = bool(cfg.get("do_resize", getattr(image_processor, "do_resize", False)))
    size_cfg = cfg.get("size", getattr(image_processor, "size", None))
    resample = int(cfg.get("resample", getattr(image_processor, "resample", 3)))

    if callable(image_processor) and any(c.__name__ in ("TorchvisionBackend", "BaseImageProcessorFast") for c in type(image_processor).__mro__):
        proc_in, resized_exact = img_u8, False
        if do_resize and size_cfg is not None and hasattr(img_u8, "shape") and len(img_u8.shape) == 3:
            _, h, w = img_u8.shape
            th, tw = _extract_target_hw(size_cfg, h, w)
            if resample == 3:
                if th != h or tw != w:
                    proc_in = tv_bicubic_u8_resize_gpu(img_u8, th, tw)
                resized_exact = True
        out: Any = None
        last_exc: TypeError | None = None
        for kw in (
            ({"do_resize": False, "return_tensors": "pt", "input_data_format": "channels_first"} if resized_exact else {"return_tensors": "pt", "input_data_format": "channels_first"}),
            {"return_tensors": "pt", "input_data_format": "channels_first"},
            {"return_tensors": "pt"},
        ):
            try:
                out = image_processor(images=proc_in, **kw)
                last_exc = None
                break
            except TypeError as exc:
                last_exc = exc
                continue
        if last_exc is not None or out is None:
            raise TypeError(
                f"image_processor {type(image_processor).__name__} rejected all fast GPU preprocessing signatures"
            ) from last_exc
        pv = out.pixel_values[0] if hasattr(out, "pixel_values") else out["pixel_values"][0]
        return pv.to(device=device, dtype=torch.float32)

    x = img_u8.to(torch.float32)
    if do_resize and size_cfg is not None:
        _, h, w = x.shape
        th, tw = _extract_target_hw(size_cfg, h, w)
        if th != h or tw != w:
            x = pil_bicubic_resize_gpu(x, th, tw) if resample == 3 else torch.floor(F.interpolate(x.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False, antialias=True)[0] + 0.5).clamp(0.0, 255.0)
    if bool(cfg.get("do_rescale", getattr(image_processor, "do_rescale", True))):
        x = (x.to(torch.float64) * float(cfg.get("rescale_factor", getattr(image_processor, "rescale_factor", 1.0 / 255.0)))).to(torch.float32)
    if bool(cfg.get("do_normalize", getattr(image_processor, "do_normalize", True))):
        mean_t = torch.tensor(cfg.get("image_mean", getattr(image_processor, "image_mean", [0.5, 0.5, 0.5])), dtype=torch.float32, device=device).view(3, 1, 1)
        std_t = torch.tensor(cfg.get("image_std", getattr(image_processor, "image_std", [0.5, 0.5, 0.5])), dtype=torch.float32, device=device).view(3, 1, 1)
        x = (x - mean_t) / std_t
    return x


def prepare_vit_images_gpu(
    bagel: Any, image_processor: Any, u8_images: list[Any], curr_kvlens: list[int], curr_rope: list[int], new_token_ids: dict[str, int]
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Build `forward_cache_update_vit` inputs 100% on GPU (zero PIL/CPU round-trip)."""
    import torch

    device = u8_images[0].device
    stride, max_img_size, p = int(bagel.latent_downsample), int(bagel.max_latent_size * bagel.latent_downsample), int(bagel.vit_patch_size)
    vit_idx, vit_lens, vit_toks, vit_pos, txt_ids, txt_idx, seqlens, pos_ids, newlens, new_rope = [], [], [], [], [], [], [], [], [], []
    _curr = 0
    for img_u8, curr_kvlen, curr_pos_id in zip(u8_images, curr_kvlens, curr_rope):
        txt_ids.append(new_token_ids["start_of_image"])
        txt_idx.append(_curr)
        _curr += 1
        img_t = _vit_preprocess_u8_gpu(_stride_align_u8_gpu(img_u8, stride=stride, max_img_size=max_img_size), image_processor)
        H, W = int(img_t.shape[1]), int(img_t.shape[2])
        if H % p != 0 or W % p != 0:
            import torch.nn.functional as F

            H, W = max(p, (H // p) * p), max(p, (W // p) * p)
            img_t = F.interpolate(img_t.unsqueeze(0), size=(H, W), mode="bicubic", align_corners=False, antialias=True)[0]
        toks = _patchify_gpu(img_t, p)
        n_tok = int(toks.shape[0])
        vit_toks.append(toks)
        vit_pos.append(bagel.get_flattened_position_ids(H, W, p, max_num_patches_per_side=bagel.vit_max_num_patch_per_side).to(device))
        vit_lens.append(n_tok)
        vit_idx.extend(range(_curr, _curr + n_tok))
        _curr += n_tok
        txt_ids.append(new_token_ids["end_of_image"])
        txt_idx.append(_curr)
        _curr += 1
        pos_ids.extend([curr_pos_id] * (n_tok + 2))
        seqlens.append(n_tok + 2)
        newlens.append(curr_kvlen + n_tok + 2)
        new_rope.append(curr_pos_id + 1)

    return {
        "packed_text_ids": torch.tensor(txt_ids, dtype=torch.long, device=device),
        "packed_text_indexes": torch.tensor(txt_idx, dtype=torch.long, device=device),
        "vit_token_seqlens": torch.tensor(vit_lens, dtype=torch.int, device=device),
        "packed_vit_tokens": torch.cat(vit_toks, dim=0),
        "packed_vit_position_ids": torch.cat(vit_pos, dim=0),
        "packed_vit_token_indexes": torch.tensor(vit_idx, dtype=torch.long, device=device),
        "packed_position_ids": torch.tensor(pos_ids, dtype=torch.long, device=device),
        "packed_seqlens": torch.tensor(seqlens, dtype=torch.int, device=device),
    }, newlens, new_rope


def update_context_from_u8_gpu(pipeline: Any, ctx: dict[str, Any], img_u8: Any, *, update_vae: bool = True, update_vit: bool = True) -> dict[str, Any]:
    """Inject a GPU `[3, H, W]` uint8 image into `ctx['past_key_values']` via VAE + ViT, zero CPU round-trip."""
    import torch

    bagel, device, dtype = pipeline.bagel, pipeline.device, pipeline.od_config.dtype
    ac_enabled = device.type != "cpu"
    with torch.inference_mode():
        if update_vae:
            seed = 10007 + (int(ctx["ropes"][0]) if ctx.get("ropes") else 0)
            use_cuda_rng = bool(torch.cuda.is_available() and (device.type == "cuda" or torch.cuda.is_initialized()))
            fork_devices = list(range(torch.cuda.device_count())) if use_cuda_rng else []
            with torch.random.fork_rng(devices=fork_devices):
                if use_cuda_rng:
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                else:
                    torch.default_generator.manual_seed(seed)
                vae_inp, new_lens, new_rope = prepare_vae_images_gpu(bagel, [img_u8], ctx["kv_lens"], ctx["ropes"], pipeline.new_token_ids)
                with torch.autocast(device_type=device.type, enabled=ac_enabled, dtype=dtype):
                    ctx["past_key_values"] = bagel.forward_cache_update_vae(pipeline.vae, ctx["past_key_values"], **vae_inp)
            ctx["kv_lens"], ctx["ropes"] = new_lens, new_rope
        if update_vit:
            vit_inp, new_lens, new_rope = prepare_vit_images_gpu(bagel, pipeline.image_processor, [img_u8], ctx["kv_lens"], ctx["ropes"], pipeline.new_token_ids)
            with torch.autocast(device_type=device.type, enabled=ac_enabled, dtype=dtype):
                ctx["past_key_values"] = bagel.forward_cache_update_vit(ctx["past_key_values"], **vit_inp)
            ctx["kv_lens"], ctx["ropes"] = new_lens, new_rope
    return ctx


class GpuInPlaceLoopback:
    """Thin pipeline-bound facade over pure GPU in-place loopback functions."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    def update_context_from_u8_gpu(self, ctx: dict[str, Any], img_u8: Any, update_vae: bool = True, update_vit: bool = True) -> dict[str, Any]:
        return update_context_from_u8_gpu(self.pipeline, ctx, img_u8, update_vae=update_vae, update_vit=update_vit)
