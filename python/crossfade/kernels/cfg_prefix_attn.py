"""Pure stateless arithmetic-intensity-gated `FlashPrefix-CFG` attention & fused Triton LSE merge kernels.

Contains zero `vllm` or `vllm_omni` imports; external attention metadata builders and FA2 module
probe order are injected once via `register_attn_kernel_hooks(...)` from `vllm_quarantine.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _merge_two_lse_fwd(
        Oa, Lse_a, Ob, Lse_b, Out,
        soa_r, soa_d, sob_r, sob_d, sout_r, sout_d,
        sla_m, sla_h, slb_m, slb_h, scale_a, scale_b,
        N_ROWS, H_Q: tl.constexpr, BLOCK_R: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        """Fused exact online-softmax LSE merge for FlashPrefix-CFG (zero transpose, `-inf` safe)."""
        offs_r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_r = offs_r < N_ROWS
        offs_m = offs_r // H_Q
        offs_h = offs_r - offs_m * H_Q
        la = tl.load(Lse_a + offs_m * sla_m + offs_h * sla_h, mask=mask_r, other=-1.0e20).to(tl.float32) * scale_a
        lb = tl.load(Lse_b + offs_m * slb_m + offs_h * slb_h, mask=mask_r, other=-1.0e20).to(tl.float32) * scale_b
        m = tl.maximum(tl.maximum(la, lb), -1.0e30)
        wa, wb = tl.exp(la - m), tl.exp(lb - m)
        denom = wa + wb
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        inv = tl.where(denom > 0.0, 1.0 / safe_denom, 0.0)
        oa = tl.load(Oa + offs_r[:, None] * soa_r + offs_d[None, :] * soa_d, mask=mask_r[:, None], other=0.0).to(tl.float32)
        ob = tl.load(Ob + offs_r[:, None] * sob_r + offs_d[None, :] * sob_d, mask=mask_r[:, None], other=0.0).to(tl.float32)
        tl.store(
            Out + offs_r[:, None] * sout_r + offs_d[None, :] * sout_d,
            (oa * (wa * inv)[:, None] + ob * (wb * inv)[:, None]).to(Out.dtype.element_ty),
            mask=mask_r[:, None],
        )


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


def _run_unshared_single_branch(
    qb: Any,
    k_suf: Any | None,
    v_suf: Any | None,
    k_loc: Any,
    v_loc: Any,
    sm_scale: float,
    attn_noncausal: Any | None = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    kb, vb = (
        (torch.cat([k_suf, k_loc], dim=0), torch.cat([v_suf, v_loc], dim=0))
        if (k_suf is not None and k_suf.shape[0] > 0)
        else (k_loc, v_loc)
    )
    if attn_noncausal is not None:
        return attn_noncausal(qb.unsqueeze(0), kb.unsqueeze(0), vb.unsqueeze(0), None).squeeze(0)
    out = F.scaled_dot_product_attention(
        qb.unsqueeze(0).permute(0, 2, 1, 3),
        kb.unsqueeze(0).permute(0, 2, 1, 3),
        vb.unsqueeze(0).permute(0, 2, 1, 3),
        is_causal=False,
        scale=sm_scale,
        enable_gqa=(qb.shape[1] != kb.shape[1]),
    )
    return out.permute(0, 2, 1, 3).squeeze(0)


class _Fa2BackendCache(dict):
    """5-tuple `(device, dtype, h_q, h_kv, head_dim)` cache with legacy 4-tuple `__contains__` compat."""

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, tuple) and len(key) == 4:
            dev_s, hq, hkv, d = key
            dev_str = str(dev_s)
            return any(
                isinstance(k, tuple)
                and len(k) == 5
                and str(k[0]) == dev_str
                and k[2] == hq
                and k[3] == hkv
                and k[4] == d
                for k in self.keys()
            )
        return False


_FA2_BACKEND_CACHE: dict[tuple[Any, Any, int, int, int], tuple[str, float, Any, bool]] = _Fa2BackendCache()
_FA2_BACKEND_ERRORS: list[str] = []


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


def get_fa2_backend_status() -> dict[str, Any]:
    return {
        "backends": {
            f"{dev}_{dt}_hq{hq}_hkv{hkv}_d{d}": kind
            for (dev, dt, hq, hkv, d), (kind, _, _, _) in _FA2_BACKEND_CACHE.items()
        },
        "has_active_fa2": any(kind in ("vllm_varlen", "flashinfer") for kind, _, _, _ in _FA2_BACKEND_CACHE.values()),
        "probe_errors": list(_FA2_BACKEND_ERRORS[-8:]),
    }


def _normalize_lse_shape(
    lse: Any, total_q: int, h_q: int, lse_scale: float = 1.0, lse_transposed: bool | None = None
) -> Any:
    if lse.ndim == 3:
        if lse.shape[0] == 1:
            lse = lse.squeeze(0)
        else:
            is_t = lse_transposed is True or (lse_transposed is None and lse.shape[1] == h_q and lse.shape[2] != h_q)
            if is_t:
                lse = lse.transpose(1, 2)
            lse = lse.reshape(-1, lse.shape[-1]).contiguous()
            if lse.shape[0] > total_q:
                lse = lse[:total_q]
            out = lse.float()
            return (out * lse_scale) if lse_scale != 1.0 else out
    if lse.ndim == 2 and (lse_transposed is True or (lse_transposed is None and lse.shape == (h_q, total_q) and h_q != total_q)):
        lse = lse.transpose(0, 1).contiguous()
    out = lse.float()
    return (out * lse_scale) if lse_scale != 1.0 else out


def _merge_two_lse_states(
    o_a: Any,
    lse_a: Any,
    o_b: Any,
    lse_b: Any,
    out: Any | None = None,
    *,
    lse_transposed: bool = False,
    lse_scale: float = 1.0,
) -> Any:
    """Exact log-sum-exp online-softmax merge for `[M, H_q, D]` outputs and `[M, H_q]` or `[H_q, M]` LSEs."""
    import torch

    m_tot, h_q, d = o_a.shape
    n_rows = m_tot * h_q
    oa_2d, ob_2d = o_a.reshape(n_rows, d).contiguous(), o_b.reshape(n_rows, d).contiguous()
    lse_a = lse_a.squeeze(0) if (lse_a.ndim == 3 and lse_a.shape[0] == 1) else lse_a
    lse_b = lse_b.squeeze(0) if (lse_b.ndim == 3 and lse_b.shape[0] == 1) else lse_b

    if HAS_TRITON and oa_2d.is_cuda and d in (64, 128) and lse_a.ndim == 2 and lse_b.ndim == 2:
        (sla_m, sla_h), (slb_m, slb_h) = (
            ((int(lse_a.stride(1)), int(lse_a.stride(0))), (int(lse_b.stride(1)), int(lse_b.stride(0))))
            if lse_transposed
            else ((int(lse_a.stride(0)), int(lse_a.stride(1))), (int(lse_b.stride(0)), int(lse_b.stride(1))))
        )
        direct = (
            out is not None
            and out.shape == (m_tot, h_q, d)
            and out.dtype == oa_2d.dtype
            and out.device == oa_2d.device
            and out.is_contiguous()
        )
        out_2d = out.view(n_rows, d) if direct else torch.empty_like(oa_2d)
        block_r = 64 if n_rows >= 256 else 16
        _merge_two_lse_fwd[(triton.cdiv(n_rows, block_r),)](
            oa_2d, lse_a, ob_2d, lse_b, out_2d,
            oa_2d.stride(0), oa_2d.stride(1), ob_2d.stride(0), ob_2d.stride(1), out_2d.stride(0), out_2d.stride(1),
            sla_m, sla_h, slb_m, slb_h, float(lse_scale), float(lse_scale),
            n_rows, H_Q=h_q, BLOCK_R=block_r, HEAD_DIM=d, num_warps=4,
        )
        res_3d = out_2d.reshape(m_tot, h_q, d)
        if out is not None and not direct:
            out.copy_(res_3d)
            return out
        return res_3d

    la_n = _normalize_lse_shape(lse_a, m_tot, h_q, lse_scale, lse_transposed=lse_transposed)
    lb_n = _normalize_lse_shape(lse_b, m_tot, h_q, lse_scale, lse_transposed=lse_transposed)
    m = torch.clamp_min(torch.maximum(la_n, lb_n), -1.0e30)
    wa, wb = torch.exp(la_n - m), torch.exp(lb_n - m)
    denom = wa + wb
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    inv = torch.where(denom > 0.0, 1.0 / safe_denom, torch.zeros_like(denom))
    merged = (o_a.float() * (wa * inv).unsqueeze(-1) + o_b.float() * (wb * inv).unsqueeze(-1)).to(o_a.dtype)
    if out is not None:
        out.copy_(merged)
        return out
    return merged


def _verify_fa2_candidate(
    res: Any,
    out_ref: Any,
    lse_ref_ln: Any,
    m_test: int,
    h_q: int,
    scales: tuple[float, ...],
    kind: str,
    fn: Any,
    tag: str,
) -> tuple[str, float, Any, bool] | None:
    if not (isinstance(res, tuple) and len(res) >= 2):
        _FA2_BACKEND_ERRORS.append(f"{tag}: expected tuple>=2, got {type(res).__name__}")
        return None
    out_c, lse_c = res[0], res[1]
    out_err = float((out_c.float() - out_ref).abs().max().item())
    if h_q == m_test:
        lse_t_candidates: tuple[bool, ...] = (False, True)
    else:
        lse_t_candidates = (bool(lse_c.ndim >= 2 and lse_c.shape[-2] == h_q and lse_c.shape[-1] == m_test),)
    for lse_t in lse_t_candidates:
        for sc in scales:
            lse_n = _normalize_lse_shape(lse_c, m_test, h_q, sc, lse_transposed=lse_t)
            lse_err = float((lse_n - lse_ref_ln).abs().max().item()) if lse_n.shape == lse_ref_ln.shape else 999.0
            if out_err < 0.05 and lse_err < 0.05:
                return (kind, sc, fn, lse_t)
    _FA2_BACKEND_ERRORS.append(f"{tag}: mismatch out_err={out_err:.4f} lse_shape={tuple(lse_c.shape)}")
    return None


@dataclass(frozen=True, slots=True)
class AttnKernelHooks:
    """Injected attention metadata builder and varlen FA2 module probe order (quarantines external backends)."""

    attn_meta_factory: Callable[..., Any] | None = None
    fa2_module_names: tuple[str, ...] = ("flash_attn",)


_ATTN_KERNEL_HOOKS: AttnKernelHooks = AttnKernelHooks()


def register_attn_kernel_hooks(
    *,
    attn_meta_factory: Callable[..., Any] | None = None,
    fa2_module_names: tuple[str, ...] | None = None,
) -> AttnKernelHooks:
    """Register external attention metadata factory and FA2 module probe list; returns previous hooks."""
    global _ATTN_KERNEL_HOOKS
    prev = _ATTN_KERNEL_HOOKS
    next_mods = prev.fa2_module_names if fa2_module_names is None else tuple(fa2_module_names)
    _ATTN_KERNEL_HOOKS = AttnKernelHooks(attn_meta_factory=attn_meta_factory, fa2_module_names=next_mods)
    if next_mods != prev.fa2_module_names:
        _FA2_BACKEND_CACHE.clear()
        _FA2_BACKEND_ERRORS.clear()
    return prev


def _probe_fa2_backend(device: Any, dtype: Any, h_q: int, h_kv: int, head_dim: int) -> tuple[str, float, Any, bool]:
    key = (device, dtype, h_q, h_kv, head_dim)
    if key in _FA2_BACKEND_CACHE:
        return _FA2_BACKEND_CACHE[key]
    import inspect
    import torch
    import torch.nn.functional as F

    ln2 = 0.6931471805599453
    m_test = 16 if h_q == 8 else 8
    n_test = 12
    sm_scale = 1.0 / math.sqrt(head_dim)
    q = torch.randn((m_test, h_q, head_dim), dtype=dtype, device=device) * 0.5
    k = torch.randn((n_test, h_kv, head_dim), dtype=dtype, device=device) * 0.5
    v = torch.randn((n_test, h_kv, head_dim), dtype=dtype, device=device) * 0.5
    g = h_q // h_kv
    kf = k.float().repeat_interleave(g, dim=1) if g > 1 else k.float()
    vf = v.float().repeat_interleave(g, dim=1) if g > 1 else v.float()
    scores = torch.einsum("qhd,khd->hqk", q.float(), kf) * sm_scale
    lse_ref_ln = torch.logsumexp(scores, dim=-1).transpose(0, 1).contiguous()
    out_ref = torch.einsum("hqk,khd->qhd", F.softmax(scores, dim=-1), vf).contiguous()

    for mod_name in _ATTN_KERNEL_HOOKS.fa2_module_names:
        try:
            fn = getattr(__import__(mod_name, fromlist=["flash_attn_varlen_func"]), "flash_attn_varlen_func", None)
            if fn is None:
                continue
            sig = inspect.signature(fn).parameters
            if "return_softmax_lse" not in sig and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values()):
                _FA2_BACKEND_ERRORS.append(f"{mod_name}: no return_softmax_lse in signature {list(sig)}")
                continue
            res = fn(
                q, k, v,
                cu_seqlens_q=torch.tensor([0, m_test], dtype=torch.int32, device=device),
                cu_seqlens_k=torch.tensor([0, n_test], dtype=torch.int32, device=device),
                max_seqlen_q=m_test, max_seqlen_k=n_test, softmax_scale=sm_scale, causal=False, return_softmax_lse=True,
            )
            entry = _verify_fa2_candidate(res, out_ref, lse_ref_ln, m_test, h_q, (1.0, ln2), "vllm_varlen", fn, mod_name)
            if entry is not None:
                _FA2_BACKEND_CACHE[key] = entry
                return entry
        except Exception as exc:
            _FA2_BACKEND_ERRORS.append(f"{mod_name}: {type(exc).__name__}: {exc}")

    try:
        from flashinfer import single_prefill_with_kv_cache

        res = single_prefill_with_kv_cache(q, k, v, causal=False, sm_scale=sm_scale, return_lse=True)
        entry = _verify_fa2_candidate(res, out_ref, lse_ref_ln, m_test, h_q, (ln2, 1.0), "flashinfer", single_prefill_with_kv_cache, "flashinfer")
        if entry is not None:
            _FA2_BACKEND_CACHE[key] = entry
            return entry
    except Exception as exc:
        _FA2_BACKEND_ERRORS.append(f"flashinfer: {type(exc).__name__}: {exc}")

    entry = ("none", 1.0, None, False)
    _FA2_BACKEND_CACHE[key] = entry
    return entry


def _run_varlen_fa2_with_lse(
    backend: tuple[str, float, Any, bool],
    q_cat: Any,
    k_cat: Any,
    v_cat: Any,
    q_lens: list[int],
    k_lens: list[int],
    sm_scale: float,
    *,
    cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
    raw_lse: bool = False,
) -> tuple[Any, Any]:
    import torch

    kind, lse_scale, fn, lse_t = backend
    total_q, h_q = int(q_cat.shape[0]), int(q_cat.shape[1])
    if kind == "vllm_varlen":
        out, lse = fn(
            q_cat, k_cat, v_cat,
            cu_seqlens_q=_get_cu_seqlens(q_lens, q_cat.device, cache=cu_seqlens_cache),
            cu_seqlens_k=_get_cu_seqlens(k_lens, q_cat.device, cache=cu_seqlens_cache),
            max_seqlen_q=max(q_lens), max_seqlen_k=max(k_lens), softmax_scale=sm_scale, causal=False, return_softmax_lse=True,
        )
        return (out, lse) if raw_lse else (out, _normalize_lse_shape(lse, total_q, h_q, lse_scale, lse_transposed=lse_t))
    if len(q_lens) == 1:
        out, lse = fn(q_cat, k_cat, v_cat, causal=False, sm_scale=sm_scale, return_lse=True)
        return (out, lse) if raw_lse else (out, _normalize_lse_shape(lse, total_q, h_q, lse_scale, lse_transposed=lse_t))
    outs, lses, q_off, k_off = [], [], 0, 0
    for ql, kl in zip(q_lens, k_lens):
        oi, li = fn(q_cat[q_off : q_off + ql], k_cat[k_off : k_off + kl], v_cat[k_off : k_off + kl], causal=False, sm_scale=sm_scale, return_lse=True)
        outs.append(oi)
        lses.append(_normalize_lse_shape(li, ql, h_q, lse_scale, lse_transposed=lse_t))
        q_off += ql
        k_off += kl
    return torch.cat(outs, dim=0), torch.cat(lses, dim=0)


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


def _run_flash_prefix_cfg(
    q_list: list[Any],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
    k_prefix: Any,
    v_prefix: Any,
    shared_branch_ids: list[int],
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    sm_scale: float,
    *,
    cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
) -> list[Any] | None:
    """FlashPrefix-CFG: single-read FA2 on shared prefix + compact varlen tail + fused Triton LSE merge."""
    q_len, h_q, head_dim = q_list[0].shape
    backend = _probe_fa2_backend(q_list[0].device, q_list[0].dtype, h_q, k_loc_list[0].shape[1], head_dim)
    if backend[0] == "none":
        return None
    import torch

    kind, lse_scale, _, lse_t = backend
    use_raw = kind == "vllm_varlen"
    num_b, b_sh = len(q_list), list(shared_branch_ids)
    unshared_ids = [b for b in range(num_b) if b not in set(b_sh)]
    ordered_ids = b_sh + unshared_ids
    n_sh_rows = len(b_sh) * q_len

    q_all = torch.cat([q_list[b] for b in ordered_ids], dim=0)
    kp = k_prefix if k_prefix.is_contiguous() else k_prefix.contiguous()
    vp = v_prefix if v_prefix.is_contiguous() else v_prefix.contiguous()
    o_pre, lse_pre = _run_varlen_fa2_with_lse(
        backend, q_all[:n_sh_rows], kp, vp, [n_sh_rows], [int(kp.shape[0])], sm_scale, cu_seqlens_cache=cu_seqlens_cache, raw_lse=use_raw
    )

    tk, tv, tlens = [], [], []
    for b in ordered_ids:
        ks, vs, kl, vl = k_suffix_list[b], v_suffix_list[b], k_loc_list[b], v_loc_list[b]
        ln = int(kl.shape[0])
        if ks is not None and vs is not None and ks.shape[0] > 0:
            tk.append(ks)
            tv.append(vs)
            ln += int(ks.shape[0])
        tk.append(kl)
        tv.append(vl)
        tlens.append(ln)
    o_tail_all, lse_tail_all = _run_varlen_fa2_with_lse(
        backend, q_all, torch.cat(tk, dim=0), torch.cat(tv, dim=0), [q_len] * len(ordered_ids), tlens, sm_scale, cu_seqlens_cache=cu_seqlens_cache, raw_lse=use_raw
    )

    o_tail_sh = o_tail_all[:n_sh_rows]
    eff_t = bool(use_raw and lse_t)
    eff_scale = lse_scale if use_raw else 1.0
    if lse_tail_all.ndim == 3 and lse_tail_all.shape[0] == 1:
        lse_tail_all = lse_tail_all.squeeze(0)
    if lse_tail_all.ndim == 3 and lse_tail_all.shape[0] == len(ordered_ids) and len(ordered_ids) > 1:
        lse_tail_sh = _normalize_lse_shape(lse_tail_all[: len(b_sh)], n_sh_rows, h_q, eff_scale, lse_transposed=eff_t)
        lse_pre = _normalize_lse_shape(lse_pre, n_sh_rows, h_q, eff_scale, lse_transposed=eff_t)
        eff_t = False
        eff_scale = 1.0
    else:
        lse_tail_sh = lse_tail_all[..., :n_sh_rows] if eff_t else lse_tail_all[:n_sh_rows]
    o_merged = _merge_two_lse_states(o_pre, lse_pre, o_tail_sh, lse_tail_sh, out=o_tail_sh, lse_transposed=eff_t, lse_scale=eff_scale)
    outs: list[Any] = [None] * num_b
    for idx_b, b in enumerate(b_sh):
        outs[b] = o_merged[idx_b * q_len : (idx_b + 1) * q_len]
    for idx_u, b in enumerate(unshared_ids):
        off = n_sh_rows + idx_u * q_len
        outs[b] = o_tail_all[off : off + q_len]
    return outs


def should_use_cascade_cfg_split(q_len: int, l_shared: int, num_shared_branches: int) -> bool:
    if q_len <= 0 or num_shared_branches < 2 or l_shared < 256:
        return False
    return (l_shared >= max(256, int(1.5 * q_len))) if q_len <= 2048 else (l_shared >= 4 * q_len)


should_use_flash_prefix_split = should_use_cascade_cfg_split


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


def _supports_packed_varlen_attn(attn_noncausal: Any) -> bool:
    return attn_noncausal is not None and callable(getattr(getattr(attn_noncausal, "attention", None), "_forward_varlen_packed", None))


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
    if not _supports_packed_varlen_attn(attn_noncausal):
        return None
    meta_factory = _ATTN_KERNEL_HOOKS.attn_meta_factory
    if meta_factory is None:
        return None
    import torch

    num_b, q_len = len(q_list), int(q_list[0].shape[0])
    q_all = torch.cat(q_list, dim=0)
    k_all, v_all, k_lens = _pack_branch_kv(num_b, shared_branch_ids, k_prefix, v_prefix, k_suffix_list, v_suffix_list, k_loc_list, v_loc_list)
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


def _run_unpadded_varlen_cfg(
    q_list: list[Any],
    k_loc_list: list[Any],
    v_loc_list: list[Any],
    k_prefix: Any | None,
    v_prefix: Any | None,
    shared_branch_ids: list[int],
    k_suffix_list: list[Any | None],
    v_suffix_list: list[Any | None],
    sm_scale: float,
    *,
    cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
) -> list[Any] | None:
    q_len, h_q, head_dim = q_list[0].shape
    backend = _probe_fa2_backend(q_list[0].device, q_list[0].dtype, h_q, k_loc_list[0].shape[1], head_dim)
    if backend[0] != "vllm_varlen":
        return None
    import torch

    num_b, fn = len(q_list), backend[2]
    q_all = torch.cat(q_list, dim=0).contiguous()
    k_all, v_all, k_lens = _pack_branch_kv(num_b, shared_branch_ids, k_prefix, v_prefix, k_suffix_list, v_suffix_list, k_loc_list, v_loc_list)
    out = fn(
        q_all, k_all.contiguous(), v_all.contiguous(),
        cu_seqlens_q=_get_cu_seqlens([q_len] * num_b, q_all.device, cache=cu_seqlens_cache),
        cu_seqlens_k=_get_cu_seqlens(k_lens, q_all.device, cache=cu_seqlens_cache),
        max_seqlen_q=q_len, max_seqlen_k=max(k_lens), softmax_scale=sm_scale, causal=False, return_softmax_lse=False,
    )
    if isinstance(out, tuple):
        out = out[0]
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
            ((k_prefix, v_prefix) if (b in shared_set and l_shared > 0 and k_prefix is not None and v_prefix is not None) else (None, None)),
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
    backend: str = "cascade_cfg",
    stats_out: dict[str, int] | None = None,
    *,
    direct_ws_cache: dict[tuple[Any, Any], dict[str, Any]] | None = None,
    cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
    attn_meta_cache: dict[tuple[Any, tuple[int, ...]], Any] | None = None,
) -> list[Any]:
    """Dispatch multi-branch CFG attention via arithmetic-intensity-gated FlashPrefix-CFG or direct workspace."""
    import torch

    num_b, q_len, head_dim = len(q_list), q_list[0].shape[0], q_list[0].shape[2]
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else sm_scale
    l_shared = int(k_prefix.shape[0]) if k_prefix is not None else 0
    args = (q_list, k_loc_list, v_loc_list, k_prefix, v_prefix, shared_branch_ids, k_suffix_list, v_suffix_list)

    if q_list[0].is_cuda:
        if backend in ("cascade_cfg", "flash_prefix"):
            if should_use_flash_prefix_split(q_len, l_shared, len(shared_branch_ids)):
                fp = _run_flash_prefix_cfg(*args, scale, cu_seqlens_cache=cu_seqlens_cache)
                if fp is not None:
                    if stats_out is not None:
                        stats_out["cascade_split_executed"] = stats_out.get("cascade_split_executed", 0) + 1
                    return fp
            else:
                pv = _run_packed_varlen_noncausal_cfg(*args, attn_noncausal, cu_seqlens_cache=cu_seqlens_cache)
                if pv is not None:
                    return pv
                if attn_noncausal is None:
                    vp = _run_unpadded_varlen_cfg(*args, scale, cu_seqlens_cache=cu_seqlens_cache)
                    if vp is not None:
                        return vp
        if backend in ("lossless_varlen", "unpadded_varlen"):
            pv = _run_packed_varlen_noncausal_cfg(*args, attn_noncausal, cu_seqlens_cache=cu_seqlens_cache)
            if pv is not None:
                return pv
        if attn_noncausal is not None and backend in ("cascade_cfg", "flash_prefix", "lossless_varlen", "unpadded_varlen"):
            dw = _run_direct_workspace_noncausal_cfg(
                *args, attn_noncausal, direct_ws_cache=direct_ws_cache, attn_meta_cache=attn_meta_cache
            )
            if dw is not None:
                return dw

    outs: list[Any] = [None] * num_b
    for b in range(num_b):
        ks, vs = k_suffix_list[b], v_suffix_list[b]
        if b in shared_branch_ids and l_shared > 0 and k_prefix is not None and v_prefix is not None:
            ks = torch.cat([k_prefix, ks], dim=0) if (ks is not None and ks.shape[0] > 0) else k_prefix
            vs = torch.cat([v_prefix, vs], dim=0) if (vs is not None and vs.shape[0] > 0) else v_prefix
        outs[b] = _run_unshared_single_branch(
            q_list[b], ks, vs, k_loc_list[b], v_loc_list[b], scale, attn_noncausal=attn_noncausal
        )
    return outs
