"""Lossless GPU execution kernels: E1 (LECP CoW-CFG), E2 (GPU Loopback), and E3 (Batch-Invariant Decode).

All three engineering enablers preserve bit-exact / strict-lossless outputs (`SSIM = 1.0000`,
exact token parity across `B = 1..16`) while eliminating HBM duplication, CPU round-trips,
and batch-size floating-point drift.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import threading
from typing import Any


# ==================== E1: LECP Copy-on-Write KV Cache ====================


@dataclass(frozen=True)
class CoWBranchSpec:
    """Descriptor for one CFG branch's view into shared prefix + private suffix."""

    branch_idx: int
    total_len: int
    shared_prefix_len: int
    suffix_len: int


def _same_storage_prefix(a: Any, b: Any, length: int) -> bool:
    if length <= 0:
        return True
    if a is None or b is None or a.shape[0] < length or b.shape[0] < length:
        return False
    return (
        a.data_ptr() == b.data_ptr()
        and a.stride() == b.stride()
        and a.dtype == b.dtype
        and a.device == b.device
    )


def _prepare_cache_read(cache: Any) -> None:
    fn = getattr(cache, "ensure_resident", None)
    if callable(fn):
        fn()


def _slot(slot_map: Any, layer_idx: int) -> Any:
    return dict.get(slot_map, layer_idx) if isinstance(slot_map, dict) else slot_map[layer_idx]


def detect_lecp_prefix_len(
    cache_a: Any, cache_b: Any, layer_check_indices: Sequence[int] | None = None
) -> int:
    """Detect Longest Exact Causal Prefix length `L` where `cache_a[:L] == cache_b[:L]` bitwise."""
    _prepare_cache_read(cache_a)
    _prepare_cache_read(cache_b)
    ka_map, va_map = cache_a.key_cache, cache_a.value_cache
    kb_map, vb_map = cache_b.key_cache, cache_b.value_cache
    ka0, kb0 = _slot(ka_map, 0), _slot(kb_map, 0)
    if ka0 is None or kb0 is None:
        return 0
    l_min = min(int(ka0.shape[0]), int(kb0.shape[0]))
    if l_min == 0:
        return 0
    num_layers = len(ka_map)
    if all(
        _same_storage_prefix(_slot(ka_map, l), _slot(kb_map, l), l_min)
        and _same_storage_prefix(_slot(va_map, l), _slot(vb_map, l), l_min)
        for l in range(num_layers)
    ):
        return l_min

    import torch

    layers = list(range(num_layers)) if layer_check_indices is None else list(layer_check_indices)

    def _prefix_eq(length: int) -> bool:
        return all(
            torch.equal(_slot(ka_map, l)[:length], _slot(kb_map, l)[:length])
            and torch.equal(_slot(va_map, l)[:length], _slot(vb_map, l)[:length])
            for l in layers
        )

    if _prefix_eq(l_min):
        return l_min
    va0, vb0 = _slot(va_map, 0), _slot(vb_map, 0)
    diff = ((ka0[:l_min] != kb0[:l_min]).reshape(l_min, -1).any(dim=1)) | (
        (va0[:l_min] != vb0[:l_min]).reshape(l_min, -1).any(dim=1)
    )
    nz = torch.nonzero(diff, as_tuple=False)
    cand = int(nz[0].item()) if nz.numel() > 0 else l_min
    if cand == 0 or _prefix_eq(cand):
        return cand
    lo, hi = 0, cand
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _prefix_eq(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def cow_fork_context(
    ctx: dict[str, Any],
    *,
    prefix_len: int | None = None,
    cache_factory: Callable[[int], Any] | None = None,
    clone_slices: bool = False,
) -> dict[str, Any]:
    """Zero-copy Copy-on-Write fork (or prefix slice) of a BAGEL context dict."""
    orig = ctx["past_key_values"]
    num_layers = int(orig.num_layers)
    forked = (cache_factory or type(orig))(num_layers)
    k0 = orig.key_cache[0]
    full_len = int(k0.shape[0]) if k0 is not None else 0
    target_len = full_len if prefix_len is None else min(full_len, max(0, int(prefix_len)))

    for l in range(num_layers):
        for src_m, dst_m in ((orig.key_cache, forked.key_cache), (orig.value_cache, forked.value_cache)):
            t = src_m[l]
            if t is None:
                dst_m[l] = None
            else:
                sl = t if (prefix_len is None or target_len == int(t.shape[0])) else t[:target_len]
                dst_m[l] = sl.clone() if clone_slices else sl

    orig_kvl = getattr(orig, "key_values_lens", None)
    forked.key_values_lens = list(orig_kvl) if orig_kvl is not None else None
    forked.cow_shared_prefix_len = 0 if clone_slices else target_len
    return {
        "kv_lens": [target_len] if prefix_len is not None else list(ctx["kv_lens"]),
        "ropes": list(ctx["ropes"]),
        "past_key_values": forked,
    }


class SharedPrefixCache:
    """Zero-copy multi-branch CFG KV container replacing `NaiveCache.merge(cfg_branch_caches)`."""

    _memo: dict[tuple[Any, ...], tuple[int, tuple[int, ...]]] = {}
    _memo_lock = threading.RLock()

    def __init__(
        self,
        num_layers: int,
        num_branches: int,
        shared_prefix_len: int,
        shared_branch_ids: list[int],
        unshared_branch_ids: list[int],
        shared_prefix_k: dict[int, Any],
        shared_prefix_v: dict[int, Any],
        branch_suffix_k: list[dict[int, Any]],
        branch_suffix_v: list[dict[int, Any]],
        branch_specs: list[CoWBranchSpec],
    ) -> None:
        self.num_layers = num_layers
        self.shared_prefix_len = shared_prefix_len
        self.shared_branch_ids = shared_branch_ids
        self.unshared_branch_ids = unshared_branch_ids
        self.shared_prefix_k = shared_prefix_k
        self.shared_prefix_v = shared_prefix_v
        self.branch_suffix_k = branch_suffix_k
        self.branch_suffix_v = branch_suffix_v
        self.branch_specs = branch_specs
        self.key_values_lens = [s.total_len for s in branch_specs]
        has_any = any(s.total_len > 0 for s in branch_specs)
        self.key_cache = {
            l: (shared_prefix_k[l] if shared_prefix_len > 0 else (branch_suffix_k[0][l] if has_any else None))
            for l in range(num_layers)
        }
        self.value_cache = {
            l: (shared_prefix_v[l] if shared_prefix_len > 0 else (branch_suffix_v[0][l] if has_any else None))
            for l in range(num_layers)
        }

    @property
    def unique_kv_tokens(self) -> int:
        return self.shared_prefix_len + sum(s.suffix_len for s in self.branch_specs)

    @property
    def naive_kv_tokens(self) -> int:
        return sum(s.total_len for s in self.branch_specs)

    @property
    def kv_reduction_ratio(self) -> float:
        return self.naive_kv_tokens / max(1, self.unique_kv_tokens)

    @classmethod
    def clear_memo(cls) -> None:
        with cls._memo_lock:
            cls._memo.clear()

    @classmethod
    def from_branch_caches(cls, caches: Sequence[Any], min_shared_tokens: int = 32) -> "SharedPrefixCache":
        num_b, num_l = len(caches), int(caches[0].num_layers)
        sig: list[Any] = [int(min_shared_tokens)]
        lens: list[int] = []
        for c in caches:
            _prepare_cache_read(c)
            k0, v0 = _slot(c.key_cache, 0), _slot(c.value_cache, 0)
            ln = int(k0.shape[0]) if k0 is not None else 0
            lens.append(ln)
            sig.extend((id(c), ln, int(k0.data_ptr()) if k0 is not None else 0, int(v0.data_ptr()) if v0 is not None else 0))
        key = tuple(sig)

        with cls._memo_lock:
            cached = cls._memo.get(key)
        if cached is not None:
            l_shared, shared_ids = cached[0], list(cached[1])
        else:
            pair_lens = {
                b: pl
                for b in range(1, num_b)
                if min(lens[0], lens[b]) >= min_shared_tokens
                and (pl := detect_lecp_prefix_len(caches[0], caches[b])) >= min_shared_tokens
            }
            l_shared, shared_ids, best_sav = 0, [], 0
            for cand_l in sorted(set(pair_lens.values()), reverse=True):
                grp = [0] + [b for b, pl in pair_lens.items() if pl >= cand_l]
                if (len(grp) - 1) * cand_l > best_sav:
                    best_sav, l_shared, shared_ids = (len(grp) - 1) * cand_l, cand_l, grp
            with cls._memo_lock:
                if len(cls._memo) > 256:
                    cls._memo.clear()
                cls._memo[key] = (l_shared, tuple(shared_ids))

        shared_set = set(shared_ids)
        unshared_ids = [b for b in range(num_b) if b not in shared_set]
        sp_k = {l: (_slot(caches[0].key_cache, l)[:l_shared] if l_shared > 0 else None) for l in range(num_l)}
        sp_v = {l: (_slot(caches[0].value_cache, l)[:l_shared] if l_shared > 0 else None) for l in range(num_l)}
        bs_k = [{l: None for l in range(num_l)} for _ in range(num_b)]
        bs_v = [{l: None for l in range(num_l)} for _ in range(num_b)]
        specs: list[CoWBranchSpec] = []
        for b, ln in enumerate(lens):
            if b in shared_set:
                suf = ln - l_shared
                if suf > 0:
                    for l in range(num_l):
                        bs_k[b][l] = _slot(caches[b].key_cache, l)[l_shared:ln]
                        bs_v[b][l] = _slot(caches[b].value_cache, l)[l_shared:ln]
                specs.append(CoWBranchSpec(b, ln, l_shared, suf))
            else:
                if ln > 0:
                    for l in range(num_l):
                        bs_k[b][l] = _slot(caches[b].key_cache, l)
                        bs_v[b][l] = _slot(caches[b].value_cache, l)
                specs.append(CoWBranchSpec(b, ln, 0, ln))
        return cls(num_l, num_b, l_shared, shared_ids, unshared_ids, sp_k, sp_v, bs_k, bs_v, specs)


# ==================== E1: Strict-Lossless Multi-Branch CoW-CFG Attention ====================


@dataclass(frozen=True, slots=True)
class AttnKernelHooks:
    """Injected attention metadata builder."""

    attn_meta_factory: Callable[..., Any] | None = None


_ATTN_KERNEL_HOOKS: AttnKernelHooks = AttnKernelHooks()


def register_attn_kernel_hooks(
    *,
    attn_meta_factory: Callable[..., Any] | None = None,
) -> AttnKernelHooks:
    """Register external attention metadata factory; returns previous hooks."""
    global _ATTN_KERNEL_HOOKS
    prev = _ATTN_KERNEL_HOOKS
    _ATTN_KERNEL_HOOKS = AttnKernelHooks(attn_meta_factory=attn_meta_factory)
    return prev


def shared_prefix_cfg_attention_ref(
    q_list: list[Any],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
    k_prefix: Any | None,
    v_prefix: Any | None,
    shared_branch_ids: list[int],
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    sm_scale: float | None = None,
    fp32_accum: bool = False,
) -> list[Any]:
    """Exact PyTorch SDPA reference (zero padding, per-branch true length)."""
    import torch
    import torch.nn.functional as F

    h_q, h_kv, head_dim = q_list[0].shape[1], k_loc_list[0].shape[1], q_list[0].shape[2]
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else sm_scale
    shared_set, outs = set(shared_branch_ids), []
    for b in range(len(q_list)):
        pk, pv = [], []
        if b in shared_set and k_prefix is not None and k_prefix.shape[0] > 0:
            pk.append(k_prefix)
            pv.append(v_prefix)
        if k_suffix_list[b] is not None and k_suffix_list[b].shape[0] > 0:
            pk.append(k_suffix_list[b])
            pv.append(v_suffix_list[b])
        pk.append(k_loc_list[b])
        pv.append(v_loc_list[b])
        kb, vb, qb = torch.cat(pk, dim=0), torch.cat(pv, dim=0), q_list[b]
        if fp32_accum:
            g = h_q // h_kv
            kbf = kb.float().repeat_interleave(g, dim=1) if g > 1 else kb.float()
            vbf = vb.float().repeat_interleave(g, dim=1) if g > 1 else vb.float()
            ob = F.scaled_dot_product_attention(
                qb.float().unsqueeze(0).permute(0, 2, 1, 3),
                kbf.unsqueeze(0).permute(0, 2, 1, 3),
                vbf.unsqueeze(0).permute(0, 2, 1, 3),
                is_causal=False,
                scale=scale,
            )
            outs.append(ob.permute(0, 2, 1, 3).squeeze(0).to(qb.dtype))
        else:
            ob = F.scaled_dot_product_attention(
                qb.unsqueeze(0).permute(0, 2, 1, 3),
                kb.unsqueeze(0).permute(0, 2, 1, 3),
                vb.unsqueeze(0).permute(0, 2, 1, 3),
                is_causal=False,
                scale=scale,
                enable_gqa=(h_q != h_kv),
            )
            outs.append(ob.permute(0, 2, 1, 3).squeeze(0))
    return outs


def _get_cu_seqlens(
    lens: list[int], device: Any, cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None
) -> Any:
    import torch

    key = (device, tuple(int(x) for x in lens))
    if cache is not None and key in cache:
        return cache[key]
    vals = [0]
    for x in lens:
        vals.append(vals[-1] + int(x))
    t = torch.tensor(vals, dtype=torch.int32, device=device)
    if cache is not None and len(cache) < 256:
        cache[key] = t
    return t


def _pack_branch_kv(
    num_branches: int,
    shared_branch_ids: list[int],
    k_prefix: Any | None,
    v_prefix: Any | None,
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
) -> tuple[Any, Any, list[int]]:
    import torch

    shared_set = set(shared_branch_ids)
    has_pre = k_prefix is not None and v_prefix is not None and int(k_prefix.shape[0]) > 0
    kp, vp, klens = [], [], []
    for b in range(num_branches):
        ln = 0
        if b in shared_set and has_pre:
            kp.append(k_prefix)
            vp.append(v_prefix)
            ln += int(k_prefix.shape[0])
        ks, vs = k_suffix_list[b], v_suffix_list[b]
        if ks is not None and vs is not None and int(ks.shape[0]) > 0:
            kp.append(ks)
            vp.append(vs)
            ln += int(ks.shape[0])
        kp.append(k_loc_list[b])
        vp.append(v_loc_list[b])
        klens.append(ln + int(k_loc_list[b].shape[0]))
    return torch.cat(kp, dim=0), torch.cat(vp, dim=0), klens


def _get_cached_left_pad_meta(
    lens: tuple[int, ...], device: Any, cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None
) -> Any:
    import torch

    max_len = max(lens)
    if all(ln == max_len for ln in lens):
        return None
    key = (device, lens)
    if cache is not None and key in cache:
        return cache[key]
    mask = torch.zeros((len(lens), max_len), dtype=torch.bool, device=device)
    for i, ln in enumerate(lens):
        mask[i, max_len - ln :] = True
    meta_factory = _ATTN_KERNEL_HOOKS.attn_meta_factory
    if meta_factory is None:
        meta = None
    else:
        try:
            meta = meta_factory(attn_mask=mask)
        except Exception:
            meta = None
    if meta is not None and cache is not None and len(cache) < 256:
        cache[key] = meta
    return meta


def _run_packed_varlen_noncausal_cfg(
    q_list: list[Any],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
    k_prefix: Any | None,
    v_prefix: Any | None,
    shared_branch_ids: list[int],
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    attn_noncausal: Any,
    *,
    cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
) -> list[Any] | None:
    if attn_noncausal is None or not callable(
        getattr(getattr(attn_noncausal, "attention", None), "_forward_varlen_packed", None)
    ):
        return None
    meta_factory = _ATTN_KERNEL_HOOKS.attn_meta_factory
    if meta_factory is None:
        return None
    import torch

    num_b, q_len = len(q_list), int(q_list[0].shape[0])
    q_all = torch.cat(q_list, dim=0)
    k_all, v_all, k_lens = _pack_branch_kv(
        num_b, shared_branch_ids, k_prefix, v_prefix, k_suffix_list, v_suffix_list, k_loc_list, v_loc_list
    )
    meta = meta_factory(extra={
        "cu_seqlens_q": _get_cu_seqlens([q_len] * num_b, q_all.device, cache=cu_seqlens_cache),
        "cu_seqlens_k": _get_cu_seqlens(k_lens, q_all.device, cache=cu_seqlens_cache),
        "max_seqlen_q": q_len,
        "max_seqlen_k": max(k_lens),
    })
    out = attn_noncausal(q_all.unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0), meta)
    if out.ndim == 4 and out.shape[0] == 1:
        out = out.squeeze(0)
    return [out[b * q_len : (b + 1) * q_len] for b in range(num_b)]


def _run_direct_workspace_noncausal_cfg(
    q_list: list[Any],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
    k_prefix: Any | None,
    v_prefix: Any | None,
    shared_branch_ids: list[int],
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    attn_noncausal: Any,
    *,
    direct_ws_cache: dict[tuple[Any, Any], dict[str, Any]] | None = None,
    attn_meta_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
) -> list[Any] | None:
    import torch

    num_b, q0 = len(q_list), q_list[0]
    q_len, h_q, head_dim = q0.shape
    h_kv, shared_set = k_loc_list[0].shape[1], set(shared_branch_ids)
    l_shared = int(k_prefix.shape[0]) if k_prefix is not None else 0
    lens = tuple(
        int(k_loc_list[b].shape[0])
        + (l_shared if (b in shared_set and l_shared > 0 and k_prefix is not None) else 0)
        + (int(k_suffix_list[b].shape[0]) if (k_suffix_list[b] is not None and k_suffix_list[b].shape[0] > 0) else 0)
        for b in range(num_b)
    )
    max_len = max(lens)
    needs_pad = any(ln != max_len for ln in lens)
    meta = _get_cached_left_pad_meta(lens, q0.device, cache=attn_meta_cache) if needs_pad else None
    if needs_pad and meta is None:
        return None
    wkey = (q0.device, q0.dtype)
    ws = direct_ws_cache.get(wkey) if direct_ws_cache is not None else None
    q_shape = (num_b, q_len, h_q, head_dim)
    fresh = (
        ws is None
        or ws["q"].shape != q_shape
        or ws["k"].shape[0] != num_b
        or ws["k"].shape[1] < max_len
        or ws["k"].shape[2:] != (h_kv, head_dim)
    )
    if fresh:
        ws = {
            "q": torch.empty(q_shape, dtype=q0.dtype, device=q0.device),
            "k": torch.empty((num_b, max_len, h_kv, head_dim), dtype=k_loc_list[0].dtype, device=q0.device),
            "v": torch.empty((num_b, max_len, h_kv, head_dim), dtype=v_loc_list[0].dtype, device=q0.device),
            "last_lens": lens,
            "last_max": max_len,
        }
        if direct_ws_cache is not None:
            direct_ws_cache[wkey] = ws
    q_buf, k_buf, v_buf = ws["q"], ws["k"][:, :max_len], ws["v"][:, :max_len]
    need_zero = fresh or ws["last_lens"] != lens or ws["last_max"] != max_len
    if need_zero:
        ws["last_lens"], ws["last_max"] = lens, max_len
    for b in range(num_b):
        q_buf[b].copy_(q_list[b])
        pad = max_len - lens[b]
        if need_zero and pad > 0:
            k_buf[b, :pad].zero_()
            v_buf[b, :pad].zero_()
        pos = pad
        for kt, vt in (
            (
                (k_prefix, v_prefix)
                if (b in shared_set and l_shared > 0 and k_prefix is not None and v_prefix is not None)
                else (None, None)
            ),
            (k_suffix_list[b], v_suffix_list[b]),
            (k_loc_list[b], v_loc_list[b]),
        ):
            if kt is not None and vt is not None and kt.shape[0] > 0:
                seg = int(kt.shape[0])
                k_buf[b, pos : pos + seg].copy_(kt)
                v_buf[b, pos : pos + seg].copy_(vt)
                pos += seg
    o_4d = attn_noncausal(q_buf, k_buf, v_buf, meta)
    return [o_4d[b] for b in range(num_b)]


def shared_prefix_cfg_attention(
    q_list: list[Any],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
    k_prefix: Any | None,
    v_prefix: Any | None,
    shared_branch_ids: list[int],
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    sm_scale: float | None = None,
    attn_noncausal: Any | None = None,
    *,
    direct_ws_cache: dict[tuple[Any, Any], dict[str, Any]] | None = None,
    cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
    attn_meta_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
) -> list[Any]:
    """Dispatch strict-lossless multi-branch CFG attention over CoW-aliased prefix KV."""
    args = (q_list, k_loc_list, v_loc_list, k_prefix, v_prefix, shared_branch_ids, k_suffix_list, v_suffix_list)
    if q_list[0].is_cuda and attn_noncausal is not None:
        pv = _run_packed_varlen_noncausal_cfg(*args, attn_noncausal, cu_seqlens_cache=cu_seqlens_cache)
        if pv is not None:
            return pv
        dw = _run_direct_workspace_noncausal_cfg(
            *args, attn_noncausal, direct_ws_cache=direct_ws_cache, attn_meta_cache=attn_meta_cache
        )
        if dw is not None:
            return dw
    return shared_prefix_cfg_attention_ref(*args, sm_scale=sm_scale, fp32_accum=False)


# ==================== E2: Zero-CPU GPU VAE -> ViT/VAE Loopback ====================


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


# ==================== E3: Batch-Invariant Decode Triton Kernels ====================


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
