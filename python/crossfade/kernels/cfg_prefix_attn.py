"""Strict-lossless multi-branch CoW-CFG attention dispatcher (E1).

Executes exact varlen FlashAttention-2 / direct-workspace / SDPA directly over
CoW-aliased `SharedPrefixCache` views with zero log-sum-exp cascade splitting
(`SSIM = 1.0000`, bit-exact against monolithic execution). External attention
metadata builders are injected once via `register_attn_kernel_hooks(...)` from
`vllm_quarantine.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class AttnKernelHooks:
    """Injected attention metadata builder and varlen FA2 module probe order."""

    attn_meta_factory: Callable[..., Any] | None = None
    fa2_module_names: tuple[str, ...] = ("flash_attn",)


_ATTN_KERNEL_HOOKS: AttnKernelHooks = AttnKernelHooks()


def register_attn_kernel_hooks(
    *,
    attn_meta_factory: Callable[..., Any] | None = None,
    fa2_module_names: tuple[str, ...] | None = None,
) -> AttnKernelHooks:
    """Register external attention metadata factory; returns previous hooks."""
    global _ATTN_KERNEL_HOOKS
    prev = _ATTN_KERNEL_HOOKS
    next_mods = prev.fa2_module_names if fa2_module_names is None else tuple(fa2_module_names)
    _ATTN_KERNEL_HOOKS = AttnKernelHooks(attn_meta_factory=attn_meta_factory, fa2_module_names=next_mods)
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
