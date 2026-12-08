"""Longest Exact Causal Prefix (LECP) CoW KV Cache for zero-copy multi-branch CFG."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable, Sequence


@dataclass
class CoWBranchSpec:
    """Descriptor for one CFG branch's view into shared prefix + private suffix."""

    branch_idx: int
    total_len: int
    shared_prefix_len: int
    suffix_len: int


def _is_same_storage_prefix(a: Any, b: Any, length: int) -> bool:
    if length <= 0:
        return True
    if a is None or b is None or a.shape[0] < length or b.shape[0] < length:
        return False
    return a.data_ptr() == b.data_ptr() and a.stride() == b.stride() and a.dtype == b.dtype and a.device == b.device


def _preserve_vmm_owner_tag(src: Any, view: Any) -> Any:
    oref = getattr(src, "_vmm_owner_ref", None)
    if oref is not None:
        try:
            view._vmm_owner_ref = oref
        except Exception:
            pass
    return view


def _prepare_cache_read_once(cache: Any) -> None:
    """Flush fast-AR buffers, touch LRU, and swap-in resident pages once before raw dict reads."""
    flush_fn = getattr(cache, "flush_fast_ar_if_dirty", None)
    if callable(flush_fn):
        flush_fn()
    touch_fn = getattr(cache, "_touch_access", None)
    if callable(touch_fn):
        touch_fn()
    parent_fn = getattr(cache, "_ensure_cow_parent_resident_if_any", None)
    if callable(parent_fn):
        parent_fn()
    ens_fn = getattr(cache, "ensure_resident", None)
    if callable(ens_fn):
        ens_fn()


def _read_layer_slot(slot_map: Any, is_dict: bool, layer_idx: int) -> Any:
    return dict.get(slot_map, layer_idx) if is_dict else slot_map[layer_idx]


def detect_lecp_prefix_len(cache_a: Any, cache_b: Any, layer_check_indices: Sequence[int] | None = None) -> int:
    """Detect Longest Exact Causal Prefix length `L` where `cache_a[:L] == cache_b[:L]` bitwise."""
    _prepare_cache_read_once(cache_a)
    _prepare_cache_read_once(cache_b)
    ka_map, va_map = cache_a.key_cache, cache_a.value_cache
    kb_map, vb_map = cache_b.key_cache, cache_b.value_cache
    ka_d, va_d = isinstance(ka_map, dict), isinstance(va_map, dict)
    kb_d, vb_d = isinstance(kb_map, dict), isinstance(vb_map, dict)

    ka0 = _read_layer_slot(ka_map, ka_d, 0)
    kb0 = _read_layer_slot(kb_map, kb_d, 0)
    if ka0 is None or kb0 is None:
        return 0
    l_min = min(int(ka0.shape[0]), int(kb0.shape[0]))
    if l_min == 0:
        return 0
    num_layers = len(ka_map)
    va0 = _read_layer_slot(va_map, va_d, 0)
    vb0 = _read_layer_slot(vb_map, vb_d, 0)
    if _is_same_storage_prefix(ka0, kb0, l_min) and _is_same_storage_prefix(va0, vb0, l_min):
        if all(
            _is_same_storage_prefix(_read_layer_slot(ka_map, ka_d, l), _read_layer_slot(kb_map, kb_d, l), l_min)
            and _is_same_storage_prefix(_read_layer_slot(va_map, va_d, l), _read_layer_slot(vb_map, vb_d, l), l_min)
            for l in range(num_layers)
        ):
            return l_min
    cow_hint = max(int(getattr(cache_a, "_cow_shared_prefix_len", 0) or 0), int(getattr(cache_b, "_cow_shared_prefix_len", 0) or 0))
    if 0 < cow_hint <= l_min and all(
        _is_same_storage_prefix(_read_layer_slot(ka_map, ka_d, l), _read_layer_slot(kb_map, kb_d, l), cow_hint)
        and _is_same_storage_prefix(_read_layer_slot(va_map, va_d, l), _read_layer_slot(vb_map, vb_d, l), cow_hint)
        for l in range(num_layers)
    ):
        return cow_hint

    import torch

    check_layers = list(range(num_layers)) if layer_check_indices is None else list(layer_check_indices)

    def _prefix_eq(length: int) -> bool:
        return all(
            torch.equal(_read_layer_slot(ka_map, ka_d, l)[:length], _read_layer_slot(kb_map, kb_d, l)[:length])
            and torch.equal(_read_layer_slot(va_map, va_d, l)[:length], _read_layer_slot(vb_map, vb_d, l)[:length])
            for l in check_layers
        )

    if _prefix_eq(l_min):
        return l_min
    diff_k = (ka0[:l_min] != kb0[:l_min]).reshape(l_min, -1).any(dim=1)
    diff_v = (va0[:l_min] != vb0[:l_min]).reshape(l_min, -1).any(dim=1)
    nz = torch.nonzero(diff_k | diff_v, as_tuple=False)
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
    ctx: dict[str, Any], *, prefix_len: int | None = None, cache_factory: Callable[[int], Any] | None = None,
    ropes: list[int] | None = None, kv_lens: list[int] | None = None, clone_slices: bool = False,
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
                sl = t if (prefix_len is None or target_len == int(t.shape[0])) else _preserve_vmm_owner_tag(t, t[:target_len])
                dst_m[l] = sl.clone() if clone_slices else sl

    orig_kvl = getattr(orig, "key_values_lens", None)
    forked.key_values_lens = list(orig_kvl) if orig_kvl is not None else None
    forked._cow_shared_prefix_len = 0 if clone_slices else target_len
    forked._cow_origin_id = None if clone_slices else id(orig)
    return {
        "kv_lens": list(kv_lens) if kv_lens is not None else ([target_len] if prefix_len is not None else list(ctx["kv_lens"])),
        "ropes": list(ropes) if ropes is not None else list(ctx["ropes"]),
        "past_key_values": forked,
    }


def rebind_cow_prefix(parent_cache: Any, child_cache: Any, prefix_len: int | None = None) -> int:
    """Rebind `child_cache` tensors as zero-copy views into `parent_cache[:L]`, freeing duplicated HBM."""
    kp0, kc0 = parent_cache.key_cache[0], child_cache.key_cache[0]
    if kp0 is None or kc0 is None:
        return 0
    len_p, len_c = int(kp0.shape[0]), int(kc0.shape[0])
    target_len = len_c if prefix_len is None else int(prefix_len)
    if target_len <= 0 or target_len != len_c or target_len > len_p:
        return 0
    for l in range(int(parent_cache.num_layers)):
        child_cache.key_cache[l] = _preserve_vmm_owner_tag(parent_cache.key_cache[l], parent_cache.key_cache[l][:target_len])
        child_cache.value_cache[l] = _preserve_vmm_owner_tag(parent_cache.value_cache[l], parent_cache.value_cache[l][:target_len])
    child_cache._cow_shared_prefix_len = target_len
    return target_len


class SharedPrefixCache:
    """Zero-copy multi-branch CFG KV container replacing `NaiveCache.merge(cfg_branch_caches)`."""

    _lecp_memo: dict[tuple[Any, ...], tuple[int, tuple[int, ...]]] = {}
    _lecp_memo_lock: threading.RLock = threading.RLock()

    def __init__(
        self, num_layers: int, num_branches: int, shared_prefix_len: int,
        shared_branch_ids: list[int], unshared_branch_ids: list[int],
        shared_prefix_k: dict[int, Any], shared_prefix_v: dict[int, Any],
        branch_suffix_k: list[dict[int, Any]], branch_suffix_v: list[dict[int, Any]],
        branch_specs: list[CoWBranchSpec],
    ) -> None:
        self.num_layers, self.num_branches, self.shared_prefix_len = num_layers, num_branches, shared_prefix_len
        self.shared_branch_ids, self.unshared_branch_ids = shared_branch_ids, unshared_branch_ids
        self.shared_prefix_k, self.shared_prefix_v = shared_prefix_k, shared_prefix_v
        self.branch_suffix_k, self.branch_suffix_v = branch_suffix_k, branch_suffix_v
        self.branch_specs = branch_specs
        self.key_values_lens = [s.total_len for s in branch_specs]
        has_any = any(s.total_len > 0 for s in branch_specs)
        self.key_cache = {l: (shared_prefix_k[l] if shared_prefix_len > 0 else (branch_suffix_k[0][l] if has_any else None)) for l in range(num_layers)}
        self.value_cache = {l: (shared_prefix_v[l] if shared_prefix_len > 0 else (branch_suffix_v[0][l] if has_any else None)) for l in range(num_layers)}

    @property
    def seq_lens(self) -> int:
        return sum(self.key_values_lens)

    @property
    def unique_kv_tokens(self) -> int:
        return self.shared_prefix_len + sum(s.suffix_len for s in self.branch_specs)

    @property
    def naive_kv_tokens(self) -> int:
        return sum(s.total_len for s in self.branch_specs)

    @property
    def padded_naive_kv_tokens(self) -> int:
        return max((s.total_len for s in self.branch_specs), default=0) * self.num_branches

    @property
    def kv_reduction_ratio(self) -> float:
        return self.naive_kv_tokens / max(1, self.unique_kv_tokens)

    @classmethod
    def clear_memo(cls) -> None:
        with cls._lecp_memo_lock:
            cls._lecp_memo.clear()

    @classmethod
    def from_branch_caches(cls, caches: Sequence[Any], min_shared_tokens: int = 32, verify_all_layers: bool = True) -> "SharedPrefixCache":
        num_b, num_l = len(caches), int(caches[0].num_layers)
        # Ensure each branch cache is flushed & resident once upfront to eliminate 168x `_prepare_read()` calls per step.
        kv_maps: list[tuple[Any, Any, bool, bool]] = []
        sig: list[Any] = [int(min_shared_tokens), bool(verify_all_layers)]
        lens: list[int] = []
        for c in caches:
            _prepare_cache_read_once(c)
            kc, vc = c.key_cache, c.value_cache
            kc_d, vc_d = isinstance(kc, dict), isinstance(vc, dict)
            kv_maps.append((kc, vc, kc_d, vc_d))
            k0 = _read_layer_slot(kc, kc_d, 0)
            v0 = _read_layer_slot(vc, vc_d, 0)
            ln = int(k0.shape[0]) if k0 is not None else 0
            lens.append(ln)
            sig.extend(
                (
                    id(c),
                    ln,
                    int(k0.data_ptr()) if k0 is not None else 0,
                    int(v0.data_ptr()) if v0 is not None else 0,
                    int(getattr(c, "_cow_shared_prefix_len", 0) or 0),
                    int(getattr(c, "mutation_gen", 0) or 0),
                )
            )
        memo_key = tuple(sig)

        with cls._lecp_memo_lock:
            cached = cls._lecp_memo.get(memo_key)
        if cached is not None:
            l_shared, shared_ids = cached[0], list(cached[1])
        else:
            layer_chk = None if verify_all_layers else [0, num_l // 2, num_l - 1]
            pair_lens = {
                b: pl for b in range(1, num_b)
                if min(lens[0], lens[b]) >= min_shared_tokens
                and (pl := detect_lecp_prefix_len(caches[0], caches[b], layer_check_indices=layer_chk)) >= min_shared_tokens
            }
            l_shared, shared_ids, best_sav = 0, [], 0
            for cand_l in sorted(set(pair_lens.values()), reverse=True):
                grp = [0] + [b for b, pl in pair_lens.items() if pl >= cand_l]
                if (len(grp) - 1) * cand_l > best_sav:
                    best_sav, l_shared, shared_ids = (len(grp) - 1) * cand_l, cand_l, grp
            with cls._lecp_memo_lock:
                if len(cls._lecp_memo) > 256:
                    cls._lecp_memo.clear()
                cls._lecp_memo[memo_key] = (l_shared, tuple(shared_ids))

        shared_set = set(shared_ids)
        unshared_ids = [b for b in range(num_b) if b not in shared_set]
        c0_k, c0_v, c0_kd, c0_vd = kv_maps[0]
        if l_shared > 0:
            sp_k = {}
            sp_v = {}
            for l in range(num_l):
                tk = _read_layer_slot(c0_k, c0_kd, l)
                tv = _read_layer_slot(c0_v, c0_vd, l)
                sp_k[l] = _preserve_vmm_owner_tag(tk, tk[:l_shared]) if tk is not None else None
                sp_v[l] = _preserve_vmm_owner_tag(tv, tv[:l_shared]) if tv is not None else None
        else:
            sp_k = {l: None for l in range(num_l)}
            sp_v = {l: None for l in range(num_l)}
        bs_k = [{l: None for l in range(num_l)} for _ in range(num_b)]
        bs_v = [{l: None for l in range(num_l)} for _ in range(num_b)]
        specs: list[CoWBranchSpec] = []
        for b, ln in enumerate(lens):
            cb_k, cb_v, cb_kd, cb_vd = kv_maps[b]
            if b in shared_set:
                suf = ln - l_shared
                if suf > 0:
                    for l in range(num_l):
                        tk = _read_layer_slot(cb_k, cb_kd, l)
                        tv = _read_layer_slot(cb_v, cb_vd, l)
                        bs_k[b][l] = _preserve_vmm_owner_tag(tk, tk[l_shared:ln]) if tk is not None else None
                        bs_v[b][l] = _preserve_vmm_owner_tag(tv, tv[l_shared:ln]) if tv is not None else None
                specs.append(CoWBranchSpec(b, ln, l_shared, suf))
            else:
                if ln > 0:
                    for l in range(num_l):
                        bs_k[b][l] = _read_layer_slot(cb_k, cb_kd, l)
                        bs_v[b][l] = _read_layer_slot(cb_v, cb_vd, l)
                specs.append(CoWBranchSpec(b, ln, 0, ln))
        return cls(num_l, num_b, l_shared, shared_ids, unshared_ids, sp_k, sp_v, bs_k, bs_v, specs)
