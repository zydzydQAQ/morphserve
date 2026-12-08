"""`BAGEL-7B-MoT` session context lifecycle, KV inspection/rollback, speculative loopback cache, and wire streaming."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from morphserve.kernels import cow_fork_context, rebind_cow_prefix
from morphserve.vmm import VmmNaiveCache

from .base import (
    NeedsMainThreadRecomputeError,
    PackedTransferState,
    copy_chunk_to_views,
    copy_views_to_chunk,
)

_NeedsMainThreadRecomputeError = NeedsMainThreadRecomputeError


def _tensor_logical_bytes(t: Any) -> int:
    return int(t.numel() * t.element_size()) if t is not None else 0


def _cache_is_swapped(pkv: Any) -> bool:
    return bool(pkv is not None and getattr(pkv, "is_swapped", False))


def _cache_seq_len(pkv: Any, layer_idx: int = 0) -> int:
    if pkv is None:
        return 0
    if callable(getattr(pkv, "peek_seq_len", None)):
        return int(pkv.peek_seq_len(layer_idx))
    kc = pkv.key_cache
    k = dict.get(kc, layer_idx) if isinstance(kc, dict) else kc[layer_idx]
    return int(k.shape[0]) if k is not None else 0


def _peek_layer_kv(pkv: Any, layer_idx: int) -> tuple[Any | None, Any | None]:
    if pkv is None:
        return None, None
    if callable(getattr(pkv, "peek_layer_kv", None)):
        return pkv.peek_layer_kv(layer_idx)
    kc, vc = pkv.key_cache, pkv.value_cache
    return (
        dict.get(kc, layer_idx) if isinstance(kc, dict) else kc[layer_idx],
        dict.get(vc, layer_idx) if isinstance(vc, dict) else vc[layer_idx],
    )


def _truncate_bagel_cache(pkv: Any, target_seq_len: int) -> None:
    """Roll back a partially updated `NaiveCache` or `VmmNaiveCache` so all layers match `target_seq_len`."""
    if pkv is None:
        return
    if callable(getattr(pkv, "truncate", None)):
        pkv.truncate(target_seq_len)
        return
    target = max(0, int(target_seq_len))
    for lidx in range(int(pkv.num_layers)):
        k, v = _peek_layer_kv(pkv, lidx)
        if target == 0:
            pkv.key_cache[lidx] = None
            pkv.value_cache[lidx] = None
            continue
        for cache_map, ten in ((pkv.key_cache, k), (pkv.value_cache, v)):
            if ten is not None and int(ten.shape[0]) > target:
                sl = ten[:target]
                try:
                    cache_map[lidx] = sl.clone() if hasattr(sl, "clone") else sl
                except BaseException:
                    cache_map[lidx] = sl


def _close_ctx_vmm_if_any(ctx: dict[str, Any] | None, *, stream_ptr: int | None = None) -> None:
    pkv = ctx.get("past_key_values") if ctx is not None else None
    if pkv is None or not hasattr(pkv, "close"):
        return
    if stream_ptr is not None:
        try:
            pkv.close(stream_ptr=stream_ptr)
            return
        except TypeError:
            pass
    pkv.close()


def _register_cow_child_if_supported(parent_pkv: Any, child_pkv: Any, prefix_len: int | None = None) -> None:
    """Register `child_pkv` on a `VmmNaiveCache` parent so parent VA reallocations atomically rebind the child."""
    if parent_pkv is not None and child_pkv is not None and parent_pkv is not child_pkv:
        reg_fn = getattr(parent_pkv, "register_cow_child", None)
        if callable(reg_fn):
            reg_fn(child_pkv, prefix_len)


def _dedup_pkv_bytes(pkv: Any, seen: dict[int, int]) -> None:
    for lidx in range(int(pkv.num_layers)):
        for t in _peek_layer_kv(pkv, lidx):
            if t is not None and hasattr(t, "data_ptr"):
                ptr = int(t.data_ptr())
                seen[ptr] = max(seen.get(ptr, 0), _tensor_logical_bytes(t))


def bagel_ctx_nbytes(ctx: dict[str, Any] | None) -> int:
    """Compute deduplicated logical GPU bytes occupied by one BAGEL KV context without swapping in."""
    pkv = ctx.get("past_key_values") if ctx is not None else None
    if pkv is None:
        return 0
    if callable(getattr(pkv, "logical_bytes", None)):
        return int(pkv.logical_bytes())
    if _cache_is_swapped(pkv):
        return int(getattr(pkv, "swapped_bytes", 0))
    seen: dict[int, int] = {}
    _dedup_pkv_bytes(pkv, seen)
    return sum(seen.values())


def pack_bagel_kv_context(ctx: dict[str, Any], device: Any = None, *, pin_memory: bool = False) -> tuple[dict[str, Any], Any]:
    """Single canonical BAGEL KV serializer for both wire shipping and pinned-host swap."""
    import torch

    pkv = ctx["past_key_values"]
    if callable(getattr(pkv, "flush_fast_ar_if_dirty", None)):
        pkv.flush_fast_ar_if_dirty()
    if _cache_is_swapped(pkv) and callable(getattr(pkv, "ensure_resident", None)):
        pkv.ensure_resident()
    num_layers = int(pkv.num_layers)
    use_raw_k = isinstance(pkv.key_cache, dict)
    use_raw_v = isinstance(pkv.value_cache, dict)
    get_k = (lambda i: dict.get(pkv.key_cache, i)) if use_raw_k else (lambda i: pkv.key_cache[i])
    get_v = (lambda i: dict.get(pkv.value_cache, i)) if use_raw_v else (lambda i: pkv.value_cache[i])
    if device is None:
        sample_k = next((get_k(i) for i in range(num_layers) if get_k(i) is not None), None)
        if sample_k is not None:
            device = sample_k.device
        elif torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")

    to_cpu = str(device) == "cpu" or getattr(device, "type", None) == "cpu"
    layer_specs: list[list[Any] | None] = []
    tensors: list[Any] = []
    total_bytes, any_cuda, cuda_dev = 0, False, None

    for lidx in range(num_layers):
        k, v = get_k(lidx), get_v(lidx)
        if k is None or v is None:
            layer_specs.append(None)
            continue
        layer_specs.append([list(k.shape), list(v.shape), str(k.dtype).replace("torch.", "")])
        tensors.extend((k, v))
        total_bytes += _tensor_logical_bytes(k) + _tensor_logical_bytes(v)
        if torch.is_tensor(k) and k.is_cuda:
            any_cuda, cuda_dev = True, k.device

    if to_cpu:
        use_pin = bool(pin_memory) and torch.cuda.is_available() and any_cuda
        flat = torch.empty((total_bytes,), dtype=torch.uint8, device="cpu", pin_memory=use_pin)
    else:
        use_pin = False
        flat = torch.empty((total_bytes,), dtype=torch.uint8, device=torch.device(device))

    cursor, target_dev = 0, None if to_cpu else torch.device(device)
    for t in tensors:
        src = t.detach()
        if target_dev is not None and src.device != target_dev:
            src = src.to(target_dev)
        src_u8 = src.contiguous().view(torch.uint8).reshape(-1)
        nb = int(src_u8.numel())
        if nb > 0:
            flat[cursor : cursor + nb].copy_(src_u8, non_blocking=use_pin)
            cursor += nb
    if to_cpu and any_cuda and cuda_dev is not None:
        torch.cuda.current_stream(cuda_dev).synchronize()

    meta = {
        "num_layers": num_layers,
        "kv_lens": list(ctx["kv_lens"]),
        "ropes": list(ctx["ropes"]),
        "total_bytes": int(flat.numel()),
        "layers": layer_specs,
    }
    return meta, flat


def unpack_bagel_kv_context(
    meta: dict[str, Any],
    flat_u8: Any,
    cache_factory: Callable[[int], Any],
    *,
    device: Any | None = None,
) -> dict[str, Any]:
    """Single canonical BAGEL KV deserializer for both wire shipping and pinned-host restore."""
    import torch

    pkv = cache_factory(int(meta["num_layers"]))
    is_vmm_cache = getattr(pkv, "vmm", None) is not None
    dst_dev = torch.device(device if device is not None else flat_u8.device)
    need_copy_to_dst = dst_dev != flat_u8.device
    is_cuda_dst = dst_dev.type == "cuda" and torch.cuda.is_available()
    non_block = bool(need_copy_to_dst and is_cuda_dst and flat_u8.is_pinned())
    can_vmm_prealloc = bool(
        is_vmm_cache
        and callable(getattr(pkv, "prealloc_layer_tensor", None))
        and (not getattr(pkv.vmm, "is_simulated", False) or dst_dev.type == "cpu")
    )

    off = 0
    try:
        for lidx, spec in enumerate(meta["layers"]):
            if spec is None:
                continue
            k_shape, v_shape, dt_name = spec
            dtype = getattr(torch, dt_name)
            elem_sz = int(torch.empty((), dtype=dtype).element_size())
            for kind, cache_map, shp in (("k", pkv.key_cache, k_shape), ("v", pkv.value_cache, v_shape)):
                nb = int(torch.Size(shp).numel() * elem_sz)
                sl = flat_u8[off : off + nb]
                off += nb
                if can_vmm_prealloc:
                    dst_t = pkv.prealloc_layer_tensor(kind, lidx, tuple(int(d) for d in shp), dtype)
                    if nb > 0:
                        dst_t.view(torch.uint8).reshape(-1).copy_(
                            sl,
                            non_blocking=bool(non_block and dst_t.device.type == "cuda"),
                        )
                elif need_copy_to_dst:
                    dst = torch.empty(shp, dtype=dtype, device=dst_dev)
                    if nb > 0:
                        dst.view(torch.uint8).reshape(-1).copy_(sl, non_blocking=non_block)
                    cache_map[lidx] = dst
                elif is_vmm_cache:
                    cache_map[lidx] = sl.view(dtype).reshape(shp)
                else:
                    cache_map[lidx] = sl.view(dtype).reshape(shp).clone()

        if need_copy_to_dst and is_cuda_dst:
            torch.cuda.current_stream(dst_dev).synchronize()
    except BaseException:
        if callable(getattr(pkv, "close", None)):
            try:
                pkv.close()
            except Exception:
                pass
        raise
    return {"kv_lens": list(meta["kv_lens"]), "ropes": list(meta["ropes"]), "past_key_values": pkv}


@dataclass
class PendingDitDeferral:
    """Unified deferred DiT turn / VAE prefill state executed right before `EXEC_DIT`."""

    turn_cmd: dict[str, Any] | None = None
    vae_paths: list[str] = field(default_factory=list)
    vae_u8: bool = False
    vae_pil: bool = False

    @property
    def is_empty(self) -> bool:
        return self.turn_cmd is None and not self.vae_paths and not self.vae_u8 and not self.vae_pil

    def copy(self) -> "PendingDitDeferral":
        return PendingDitDeferral(
            turn_cmd=dict(self.turn_cmd) if self.turn_cmd is not None else None,
            vae_paths=list(self.vae_paths),
            vae_u8=self.vae_u8,
            vae_pil=self.vae_pil,
        )

    def to_meta(self) -> dict[str, Any]:
        return {
            "pending_dit_turn": dict(self.turn_cmd) if self.turn_cmd is not None else None,
            "pending_vae_paths": list(self.vae_paths),
            "pending_vae_u8": self.vae_u8,
            "pending_vae_pil": self.vae_pil,
        }

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "PendingDitDeferral | None":
        obj = cls(
            turn_cmd=dict(meta["pending_dit_turn"]) if meta.get("pending_dit_turn") is not None else None,
            vae_paths=[str(p) for p in (meta.get("pending_vae_paths") or [])],
            vae_u8=bool(meta.get("pending_vae_u8", False)),
            vae_pil=bool(meta.get("pending_vae_pil", False)),
        )
        return None if obj.is_empty else obj


@dataclass
class SpeculativeLoopbackCache:
    """Innovation 3: Think-time read-only precomputed VAE latent + ViT features for `session.last_img_u8` (`HOLD-6` exact)."""

    img_obj_id: int
    img_shape: tuple[int, ...]
    expected_rope0: int
    vae_base_input: dict[str, Any] | None = None
    vae_latent: Any = None
    vae_num_tokens: int = 0
    vit_base_input: dict[str, Any] | None = None
    vit_features: Any = None
    vit_num_tokens: int = 0
    created_s: float = 0.0

    def matches_image(self, img_u8: Any) -> bool:
        return img_u8 is not None and id(img_u8) == self.img_obj_id and tuple(int(d) for d in getattr(img_u8, "shape", ())) == self.img_shape

    def matches_vae(self, img_u8: Any, rope0: int) -> bool:
        return self.matches_image(img_u8) and self.vae_base_input is not None and self.vae_latent is not None and int(rope0) == self.expected_rope0

    def matches_vit(self, img_u8: Any) -> bool:
        return self.matches_image(img_u8) and self.vit_base_input is not None

    def approx_bytes(self) -> int:
        total = _tensor_logical_bytes(self.vae_latent) + _tensor_logical_bytes(self.vit_features)
        for d in (self.vae_base_input, self.vit_base_input):
            if isinstance(d, dict):
                total += sum(_tensor_logical_bytes(v) for v in d.values() if hasattr(v, "numel") and hasattr(v, "element_size"))
        return total


class _CachedVaeEncodeProxy:
    """One-shot VAE proxy returning a precomputed read-only latent from `.encode()`."""

    def __init__(self, real_vae: Any, cached_latent: Any) -> None:
        self._real_vae, self._cached_latent, self._consumed = real_vae, cached_latent, False

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        if not self._consumed:
            self._consumed = True
            return self._cached_latent
        return self._real_vae.encode(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_vae, name)


@contextmanager
def _one_shot_vit_cache(vit_model: Any, cached_features: Any):
    """Serve cached `vit_model` output for one forward call and always restore `forward`."""
    orig_fwd, consumed = vit_model.forward, False

    def _cached_fwd(*args: Any, **kwargs: Any) -> Any:
        nonlocal consumed
        if not consumed:
            consumed = True
            return cached_features
        return orig_fwd(*args, **kwargs)

    vit_model.forward = _cached_fwd
    try:
        yield
    finally:
        vit_model.forward = orig_fwd


class BagelSessionContext:
    """Typed `SessionContext` for `BAGEL-7B-MoT` (`tight_mot`) with atomic OOM rollback, CoW lifecycle & unified swap."""

    def __init__(
        self,
        main_ctx: dict[str, Any] | None,
        *,
        cfg_text_ctx: dict[str, Any] | None = None,
        cfg_img_ctx: dict[str, Any] | None = None,
        cfg_text_prefix_len: int = 0,
        pending_deferral: PendingDitDeferral | None = None,
        pending_vae_only_paths: list[str] | None = None,
        last_img_u8: Any = None,
        last_img_pil: Any = None,
        replay_events: list[dict[str, Any]] | None = None,
        last_dit_cfg_split_idx: int = -1,
        last_dit_prompt: str | None = None,
    ) -> None:
        self.main_ctx = main_ctx
        self.cfg_text_ctx = cfg_text_ctx
        self.cfg_img_ctx = cfg_img_ctx
        self.cfg_text_prefix_len = int(cfg_text_prefix_len)
        self.pending_deferral = None if (pending_deferral is None or pending_deferral.is_empty) else pending_deferral
        self.pending_vae_only_paths = [str(p) for p in (pending_vae_only_paths or [])]
        self.last_img_u8 = last_img_u8
        self.last_img_pil = last_img_pil
        self._swapped_host_bundle: dict[str, Any] | None = None
        self.replay_events: list[dict[str, Any]] = list(replay_events or [])
        self.is_dropped_for_recompute = False
        self._recompute_dropped_bytes = 0
        self._dropped_cfg_snapshot: dict[str, Any] | None = None
        self._last_dit_cfg_split_idx = int(last_dit_cfg_split_idx)
        self._last_dit_prompt = last_dit_prompt
        self.speculative_loopback: SpeculativeLoopbackCache | None = None

    def clear_speculative_loopback(self) -> int:
        """Drop any read-only speculative VAE/ViT feature cache at zero KV cost."""
        cache = self.speculative_loopback
        if cache is None:
            return 0
        freed = cache.approx_bytes()
        self.speculative_loopback = None
        return freed

    @property
    def main_pkv(self) -> Any | None:
        return self.main_ctx.get("past_key_values") if self.main_ctx is not None else None

    @property
    def main_session_id(self) -> int:
        pkv = self.main_pkv
        return int(getattr(pkv, "session_id", 0)) if pkv is not None else 0

    @property
    def is_swapped(self) -> bool:
        return self._swapped_host_bundle is not None or _cache_is_swapped(self.main_pkv)

    @property
    def has_pending_deferral(self) -> bool:
        return self.pending_deferral is not None and not self.pending_deferral.is_empty

    def ensure_deferral(self) -> PendingDitDeferral:
        if self.pending_deferral is None:
            self.pending_deferral = PendingDitDeferral()
        return self.pending_deferral

    def main_seq_len(self) -> int:
        return _cache_seq_len(self.main_pkv, 0)

    def has_live_main_kv(self) -> bool:
        if self.is_dropped_for_recompute or self._swapped_host_bundle is not None or self.main_pkv is None:
            return False
        pkv = self.main_pkv
        if isinstance(pkv, VmmNaiveCache) or bool(getattr(pkv, "uses_vmm_backing", False)):
            mapped_attr = getattr(pkv, "mapped_bytes", None)
            if mapped_attr is not None:
                return (int(mapped_attr()) if callable(mapped_attr) else int(mapped_attr)) > 0
        return (not self.is_swapped) and self.main_seq_len() > 0

    def mark_active(self) -> None:
        if self.main_pkv is not None and callable(getattr(self.main_pkv, "mark_active", None)):
            self.main_pkv.mark_active()

    def mark_thinking(self, *, trigger_watermark_check: bool = False) -> None:
        if self.main_pkv is not None and callable(getattr(self.main_pkv, "mark_thinking", None)):
            self.main_pkv.mark_thinking(trigger_watermark_check=trigger_watermark_check)

    def drop_cfg_branches(self, *, stream_ptr: int | None = None) -> None:
        _close_ctx_vmm_if_any(self.cfg_text_ctx, stream_ptr=stream_ptr)
        _close_ctx_vmm_if_any(self.cfg_img_ctx, stream_ptr=stream_ptr)
        self.cfg_text_ctx = self.cfg_img_ctx = None
        self.cfg_text_prefix_len = 0

    def rollback_main_kv(self, target_seq_len: int) -> None:
        if self.main_ctx is not None:
            _truncate_bagel_cache(self.main_ctx.get("past_key_values"), target_seq_len)

    @contextmanager
    def atomic_kv_update(self, *, preserve_existing_cfg: bool = False):
        """Snapshot main KV lengths, CFG branches, and deferral state; roll back atomically on any exception."""
        orig_main_pkv = self.main_pkv
        orig_seq_len = self.main_seq_len()
        orig_kv_lens = list(self.main_ctx["kv_lens"]) if self.main_ctx is not None else [0]
        orig_ropes = list(self.main_ctx["ropes"]) if self.main_ctx is not None else [0]
        orig_cfg_text = self.cfg_text_ctx if preserve_existing_cfg else None
        orig_cfg_img = self.cfg_img_ctx if preserve_existing_cfg else None
        orig_prefix_len = self.cfg_text_prefix_len if preserve_existing_cfg else 0
        orig_ct_pkv = orig_cfg_text.get("past_key_values") if orig_cfg_text is not None else None
        orig_ci_pkv = orig_cfg_img.get("past_key_values") if orig_cfg_img is not None else None
        orig_ct_len = _cache_seq_len(orig_ct_pkv, 0) if orig_ct_pkv is not None else 0
        orig_ct_cow = bool(orig_ct_pkv is not None and orig_ct_len > 0 and int(getattr(orig_ct_pkv, "_cow_shared_prefix_len", 0) or 0) == orig_ct_len)
        orig_ct_kv_lens = list(orig_cfg_text["kv_lens"]) if orig_cfg_text is not None else []
        orig_ct_ropes = list(orig_cfg_text["ropes"]) if orig_cfg_text is not None else []
        orig_deferral = self.pending_deferral.copy() if self.pending_deferral is not None else None
        orig_vae_only = list(self.pending_vae_only_paths)
        orig_replay_len = len(self.replay_events)
        orig_split_idx, orig_dit_prompt = self._last_dit_cfg_split_idx, self._last_dit_prompt
        try:
            yield self
        except BaseException:
            if self.main_ctx is not None:
                cur_main_pkv = self.main_ctx.get("past_key_values")
                if orig_main_pkv is not None and cur_main_pkv is not None and cur_main_pkv is not orig_main_pkv:
                    _close_ctx_vmm_if_any(self.main_ctx)
                    self.main_ctx["past_key_values"] = orig_main_pkv
                _truncate_bagel_cache(self.main_ctx.get("past_key_values"), orig_seq_len)
                self.main_ctx["kv_lens"], self.main_ctx["ropes"] = orig_kv_lens, orig_ropes
            if preserve_existing_cfg:
                if self.cfg_text_ctx is not None and self.cfg_text_ctx is not orig_cfg_text:
                    if self.cfg_text_ctx.get("past_key_values") is not orig_ct_pkv:
                        _close_ctx_vmm_if_any(self.cfg_text_ctx)
                if self.cfg_img_ctx is not None and self.cfg_img_ctx is not orig_cfg_img:
                    if self.cfg_img_ctx.get("past_key_values") is not orig_ci_pkv:
                        _close_ctx_vmm_if_any(self.cfg_img_ctx)
                self.cfg_text_ctx, self.cfg_img_ctx, self.cfg_text_prefix_len = orig_cfg_text, orig_cfg_img, orig_prefix_len
                if orig_cfg_text is not None:
                    rebound_cow = False
                    if orig_ct_cow and self.main_pkv is not None and orig_ct_pkv is not None and orig_ct_len <= orig_seq_len:
                        k_c0, _ = _peek_layer_kv(orig_ct_pkv, 0)
                        if k_c0 is not None and int(k_c0.shape[0]) > orig_ct_len:
                            orig_ct_pkv.key_cache[0] = k_c0[:orig_ct_len]
                        rebound_cow = rebind_cow_prefix(self.main_pkv, orig_ct_pkv, prefix_len=orig_ct_len) == orig_ct_len
                        if rebound_cow:
                            _register_cow_child_if_supported(self.main_pkv, orig_ct_pkv, orig_ct_len)
                    if not rebound_cow:
                        _truncate_bagel_cache(orig_ct_pkv, orig_ct_len)
                    orig_cfg_text["kv_lens"], orig_cfg_text["ropes"] = orig_ct_kv_lens, orig_ct_ropes
            else:
                self.drop_cfg_branches()
            self.pending_deferral, self.pending_vae_only_paths = orig_deferral, orig_vae_only
            del self.replay_events[orig_replay_len:]
            self._last_dit_cfg_split_idx, self._last_dit_prompt = orig_split_idx, orig_dit_prompt
            raise

    def _pkv_aliases_main(self, child_pkv: Any) -> bool:
        mpkv = self.main_pkv
        if mpkv is None or child_pkv is None:
            return False
        mk0, mv0 = _peek_layer_kv(mpkv, 0)
        ck0, cv0 = _peek_layer_kv(child_pkv, 0)
        if mk0 is None or ck0 is None:
            return False
        oref = getattr(ck0, "_vmm_owner_ref", None)
        if oref is not None and oref() is mpkv:
            return True
        if hasattr(mk0, "data_ptr") and hasattr(ck0, "data_ptr") and int(mk0.data_ptr()) == int(ck0.data_ptr()):
            if mv0 is None or cv0 is None:
                return True
            return hasattr(mv0, "data_ptr") and hasattr(cv0, "data_ptr") and int(mv0.data_ptr()) == int(cv0.data_ptr())
        return False

    def _cfg_text_is_pure_cow_prefix(self) -> bool:
        if self.cfg_text_ctx is None:
            return True
        ct_pkv = self.cfg_text_ctx.get("past_key_values")
        if ct_pkv is None:
            return True
        ct_len = _cache_seq_len(ct_pkv, 0)
        if ct_len <= 0:
            return True
        if self.cfg_text_prefix_len <= 0 or ct_len != self.cfg_text_prefix_len:
            return False
        if self.main_pkv is None or ct_len > self.main_seq_len():
            return False
        return self._pkv_aliases_main(ct_pkv)

    def _fork_from_main(self, aux_cache_factory: Callable[[int], Any], *, use_cow: bool) -> tuple[dict[str, Any] | None, int]:
        assert self.main_ctx is not None
        cur_len = self.main_seq_len()
        if cur_len <= 0:
            return None, 0
        forked = cow_fork_context(
            self.main_ctx,
            prefix_len=cur_len,
            cache_factory=aux_cache_factory,
            ropes=self.main_ctx["ropes"],
            kv_lens=self.main_ctx["kv_lens"],
            clone_slices=(not use_cow),
        )
        if use_cow and forked is not None:
            _register_cow_child_if_supported(self.main_pkv, forked.get("past_key_values"), cur_len)
        return forked, cur_len

    def fork_cfg_text(self, aux_cache_factory: Callable[[int], Any], *, use_cow: bool) -> int:
        self.cfg_text_ctx, self.cfg_text_prefix_len = self._fork_from_main(aux_cache_factory, use_cow=use_cow)
        return self.cfg_text_prefix_len

    def fork_cfg_img_from_main(self, aux_cache_factory: Callable[[int], Any], *, use_cow: bool) -> None:
        self.cfg_img_ctx, _ = self._fork_from_main(aux_cache_factory, use_cow=use_cow)

    def rebind_cow_branches(self, *, use_cow: bool) -> None:
        if not use_cow or self.main_pkv is None:
            return
        if self.cfg_text_ctx is not None and self.cfg_text_ctx.get("past_key_values") is not None:
            ct_pkv = self.cfg_text_ctx["past_key_values"]
            rebound = rebind_cow_prefix(self.main_pkv, ct_pkv)
            if rebound > 0:
                _register_cow_child_if_supported(self.main_pkv, ct_pkv, rebound)
        if self.cfg_img_ctx is not None and self.cfg_img_ctx.get("past_key_values") is not None:
            ci_pkv = self.cfg_img_ctx["past_key_values"]
            should_rebind_img = (
                self.cfg_text_prefix_len == 0
                or int(getattr(ci_pkv, "_cow_shared_prefix_len", 0) or 0) > 0
                or getattr(ci_pkv, "_cow_origin_id", None) == id(self.main_pkv)
                or self._pkv_aliases_main(ci_pkv)
            )
            if should_rebind_img:
                rebound_img = rebind_cow_prefix(self.main_pkv, ci_pkv)
                if rebound_img > 0:
                    _register_cow_child_if_supported(self.main_pkv, ci_pkv, rebound_img)

    def logical_bytes(self) -> int:
        if self.is_dropped_for_recompute:
            return int(self._recompute_dropped_bytes)
        if self._swapped_host_bundle is not None:
            return int(self._swapped_host_bundle["total_bytes"])
        swapped_vmm_b, seen = 0, {}
        for ctx in (self.main_ctx, self.cfg_text_ctx, self.cfg_img_ctx):
            pkv = ctx.get("past_key_values") if ctx is not None else None
            if pkv is None:
                continue
            if _cache_is_swapped(pkv):
                swapped_vmm_b += int(getattr(pkv, "swapped_bytes", 0))
            else:
                _dedup_pkv_bytes(pkv, seen)
        return swapped_vmm_b + sum(seen.values()) + _tensor_logical_bytes(self.last_img_u8)

    def swap_out(self, *, vmm: Any = None, use_cow: bool = True, pin_memory: bool | None = None) -> tuple[int, bool]:
        if self._swapped_host_bundle is not None or self.main_ctx is None or self.main_pkv is None:
            return 0, False
        self.clear_speculative_loopback()
        pkv = self.main_pkv
        can_vmm_only_swap = bool(
            vmm is not None
            and isinstance(pkv, VmmNaiveCache)
            and self.cfg_img_ctx is None
            and (self.cfg_text_ctx is None or (use_cow and self._cfg_text_is_pure_cow_prefix()))
        )
        if can_vmm_only_swap:
            mapped_attr = getattr(pkv, "mapped_bytes", None)
            if mapped_attr is not None:
                if (int(mapped_attr()) if callable(mapped_attr) else int(mapped_attr)) <= 0:
                    return 0, False
            elif self.is_swapped:
                return 0, False
            reclaimed = int(pkv.swap_out_async())
            if callable(getattr(vmm, "flush_kv_swaps", None)):
                vmm.flush_kv_swaps()
            if self.last_img_u8 is not None and getattr(self.last_img_u8, "is_cuda", False):
                self.last_img_u8 = self.last_img_u8.detach().cpu()
            return reclaimed, False

        if self.is_swapped:
            return 0, False

        import torch

        cfg_text_seq = _cache_seq_len(self.cfg_text_ctx["past_key_values"], 0) if self.cfg_text_ctx is not None else 0
        has_cfg_text = cfg_text_seq > 0
        cfg_text_is_prefix_only = bool(has_cfg_text and self.cfg_text_prefix_len > 0 and cfg_text_seq == self.cfg_text_prefix_len)
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        branches: dict[str, tuple[dict[str, Any], Any]] = {}
        total_bytes = 0
        for name, bctx in (
            ("main_ctx", self.main_ctx),
            ("cfg_text_ctx", self.cfg_text_ctx if (has_cfg_text and not cfg_text_is_prefix_only) else None),
            ("cfg_img_ctx", self.cfg_img_ctx if (self.cfg_img_ctx is not None and _cache_seq_len(self.cfg_img_ctx.get("past_key_values"), 0) > 0) else None),
        ):
            if bctx is not None:
                bm, bf = pack_bagel_kv_context(bctx, device="cpu", pin_memory=use_pin)
                branches[name] = (bm, bf)
                total_bytes += int(bm["total_bytes"])

        bundle = {
            "total_bytes": total_bytes,
            "branches": branches,
            "cfg_text_is_prefix_only": cfg_text_is_prefix_only,
            "cfg_text_prefix_len": self.cfg_text_prefix_len,
            "cfg_text_ropes": list(self.cfg_text_ctx["ropes"]) if (has_cfg_text and self.cfg_text_ctx is not None) else None,
            "cfg_text_kv_lens": list(self.cfg_text_ctx["kv_lens"]) if (has_cfg_text and self.cfg_text_ctx is not None) else None,
        }
        self.drop_cfg_branches()
        _close_ctx_vmm_if_any(self.main_ctx)
        self.main_ctx = None
        if self.last_img_u8 is not None and getattr(self.last_img_u8, "is_cuda", False):
            self.last_img_u8 = self.last_img_u8.detach().cpu()
        self._swapped_host_bundle = bundle
        return total_bytes, True

    def drop_for_recompute(self, *, device: Any = None) -> int:
        """Drop live GPU KV tensors completely (`kv_eviction_mode='recompute'`), keeping only lightweight replay history."""
        if self.is_dropped_for_recompute or self.is_swapped or self.main_ctx is None:
            return 0
        self.clear_speculative_loopback()
        import torch

        freed = self.logical_bytes()
        self._dropped_cfg_snapshot = (
            {"split_idx": int(self._last_dit_cfg_split_idx), "prompt": self._last_dit_prompt}
            if (self.cfg_text_ctx is not None or self.cfg_img_ctx is not None)
            else None
        )
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                stream = (
                    torch.cuda.current_stream(device)
                    if (device is not None and getattr(device, "type", "cuda") == "cuda")
                    else torch.cuda.current_stream()
                )
                stream.synchronize()
            except Exception:
                pass
        self.drop_cfg_branches()
        _close_ctx_vmm_if_any(self.main_ctx)
        self.main_ctx = None
        if self.last_img_u8 is not None and torch.is_tensor(self.last_img_u8) and self.last_img_u8.is_cuda:
            self.last_img_u8 = self.last_img_u8.detach().cpu()
        self.is_dropped_for_recompute = True
        self._recompute_dropped_bytes = int(freed)
        return int(freed)

    def ensure_resident(
        self,
        *,
        device: Any,
        main_cache_factory: Callable[[int], Any],
        aux_cache_factory: Callable[[int], Any],
        use_cow_rebind: bool,
        vmm: Any = None,
    ) -> tuple[int, bool]:
        bundle = self._swapped_host_bundle
        if bundle is not None:
            branches = bundle["branches"]
            main_ctx = unpack_bagel_kv_context(*branches["main_ctx"], main_cache_factory, device=device)
            prefix_len = int(bundle.get("cfg_text_prefix_len", 0))
            cfg_text_ctx = None
            if "cfg_text_ctx" in branches:
                cfg_text_ctx = unpack_bagel_kv_context(*branches["cfg_text_ctx"], aux_cache_factory, device=device)
                if use_cow_rebind:
                    rebound = rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])
                    if rebound > 0:
                        _register_cow_child_if_supported(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"], rebound)
            elif bundle.get("cfg_text_is_prefix_only") and prefix_len > 0:
                cfg_text_ctx = cow_fork_context(
                    main_ctx,
                    prefix_len=prefix_len,
                    cache_factory=aux_cache_factory,
                    ropes=bundle.get("cfg_text_ropes"),
                    kv_lens=bundle.get("cfg_text_kv_lens"),
                    clone_slices=(not use_cow_rebind),
                )
                if use_cow_rebind and cfg_text_ctx is not None:
                    _register_cow_child_if_supported(main_ctx["past_key_values"], cfg_text_ctx.get("past_key_values"), prefix_len)
            cfg_img_ctx = unpack_bagel_kv_context(*branches["cfg_img_ctx"], aux_cache_factory, device=device) if "cfg_img_ctx" in branches else None
            self.main_ctx, self.cfg_text_ctx, self.cfg_img_ctx = main_ctx, cfg_text_ctx, cfg_img_ctx
            self.cfg_text_prefix_len = prefix_len
            self._swapped_host_bundle = None
            return int(bundle["total_bytes"]), True

        pkv = self.main_pkv
        if pkv is not None and _cache_is_swapped(pkv):
            pkv.ensure_resident()
            if vmm is not None and callable(getattr(vmm, "flush_kv_swaps", None)):
                vmm.flush_kv_swaps()
            self.rebind_cow_branches(use_cow=use_cow_rebind)
        return 0, False

    def close(self, *, stream_ptr: int | None = None) -> int:
        released_host_b = int(self._swapped_host_bundle["total_bytes"]) if self._swapped_host_bundle is not None else 0
        self._swapped_host_bundle = None
        self.drop_cfg_branches(stream_ptr=stream_ptr)
        _close_ctx_vmm_if_any(self.main_ctx, stream_ptr=stream_ptr)
        self.main_ctx = self.pending_deferral = self._dropped_cfg_snapshot = self.last_img_u8 = self.last_img_pil = None
        self.clear_speculative_loopback()
        self.pending_vae_only_paths.clear()
        self.replay_events.clear()
        self.is_dropped_for_recompute = False
        self._recompute_dropped_bytes = 0
        return released_host_b


def _collect_kv_context_views(
    ctx: dict[str, Any],
    target_dev: Any,
    *,
    allow_vmm_host_swapped: bool = False,
) -> tuple[dict[str, Any], list[Any]]:
    import torch

    pkv = ctx["past_key_values"]
    if callable(getattr(pkv, "flush_fast_ar_if_dirty", None)):
        pkv.flush_fast_ar_if_dirty()
    num_layers = int(getattr(pkv, "num_layers", len(pkv.key_cache)))
    if allow_vmm_host_swapped and callable(getattr(pkv, "collect_direct_stream_views", None)):
        direct = pkv.collect_direct_stream_views(target_dev)
        if direct is not None:
            layer_specs, views, total_bytes = direct
            return {
                "num_layers": num_layers,
                "kv_lens": list(ctx["kv_lens"]),
                "ropes": list(ctx["ropes"]),
                "total_bytes": int(total_bytes),
                "layers": layer_specs,
            }, views
        if getattr(pkv, "is_swapped", False):
            raise NeedsMainThreadRecomputeError("vmm_direct_swapped_view_unavailable")
    if getattr(pkv, "is_swapped", False) and callable(getattr(pkv, "ensure_resident", None)):
        pkv.ensure_resident()
    use_raw = isinstance(pkv.key_cache, dict)
    get_k = (lambda i: dict.get(pkv.key_cache, i)) if use_raw else (lambda i: pkv.key_cache[i])
    get_v = (lambda i: dict.get(pkv.value_cache, i)) if use_raw else (lambda i: pkv.value_cache[i])

    layer_specs: list[list[Any] | None] = []
    views: list[Any] = []
    total_bytes = 0
    for lidx in range(num_layers):
        k, v = get_k(lidx), get_v(lidx)
        if k is None or v is None:
            layer_specs.append(None)
            continue
        layer_specs.append([list(k.shape), list(v.shape), str(k.dtype).replace("torch.", "")])
        for t in (k, v):
            src = t.detach()
            if src.device != target_dev:
                src = src.to(target_dev)
            u8 = (src if src.is_contiguous() else src.contiguous()).view(torch.uint8).reshape(-1)
            views.append(u8)
            total_bytes += int(u8.numel())
    return {
        "num_layers": num_layers,
        "kv_lens": list(ctx["kv_lens"]),
        "ropes": list(ctx["ropes"]),
        "total_bytes": int(total_bytes),
        "layers": layer_specs,
    }, views


def _encode_wire_replay_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not events:
        return []
    import base64
    import io
    from PIL import Image

    wire: list[dict[str, Any]] = []
    for ev in events:
        kind = str(ev.get("kind", ""))
        if kind == "text":
            wire.append({"kind": "text", "text": str(ev.get("text", ""))})
        elif kind == "image_path":
            wire.append({"kind": "image_path", "path": str(ev.get("path", "")), "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
        elif kind in ("image_cpu_u8", "image_pil"):
            pil = Image.fromarray(ev["tensor"].detach().cpu().numpy().transpose(1, 2, 0)) if (kind == "image_cpu_u8" and ev.get("tensor") is not None) else (ev["pil"].convert("RGB") if (kind == "image_pil" and ev.get("pil") is not None) else None)
            if pil is not None:
                buf = io.BytesIO()
                pil.save(buf, format="PNG")
                wire.append({"kind": "image_png_b64", "b64": base64.b64encode(buf.getvalue()).decode("ascii"), "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
    return wire


def _decode_wire_replay_events(meta: dict[str, Any]) -> list[dict[str, Any]]:
    raw = meta.get("replay_events")
    if not raw:
        return []
    import base64
    import io
    from PIL import Image

    out: list[dict[str, Any]] = []
    for ev in raw:
        kind = str(ev.get("kind", ""))
        if kind == "text":
            out.append({"kind": "text", "text": str(ev.get("text", ""))})
        elif kind == "image_path":
            out.append({"kind": "image_path", "path": str(ev.get("path", "")), "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
        elif kind == "image_png_b64" and ev.get("b64"):
            pil = Image.open(io.BytesIO(base64.b64decode(str(ev["b64"])))).convert("RGB")
            out.append({"kind": "image_pil", "pil": pil, "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
    return out


def collect_bagel_stream_views(
    session: BagelSessionContext,
    include_cfg_text_dup: bool,
    device: Any,
    *,
    allow_vmm_host_swapped: bool = False,
) -> tuple[dict[str, Any], list[Any]]:
    """Collect ordered flat uint8 views & wire metadata for `BagelSessionContext` with zero KV staging copies."""
    import numpy as np
    import torch

    assert session.main_ctx is not None
    target_dev = torch.device(device)
    cfg_text_ctx, cfg_img_ctx = session.cfg_text_ctx, session.cfg_img_ctx
    has_cfg_text = cfg_text_ctx is not None and _cache_seq_len(cfg_text_ctx.get("past_key_values"), 0) > 0
    defer_meta = session.pending_deferral.to_meta() if session.pending_deferral is not None else PendingDitDeferral().to_meta()

    named_items: list[tuple[str, dict[str, Any]]] = [("main", session.main_ctx)]
    if include_cfg_text_dup and has_cfg_text and cfg_text_ctx is not None:
        named_items.append(("cfg_text", cfg_text_ctx))
    if cfg_img_ctx is not None and _cache_seq_len(cfg_img_ctx.get("past_key_values"), 0) > 0:
        named_items.append(("cfg_img", cfg_img_ctx))

    # Bug-03 guard: when `main_ctx` is VMM-swapped (`allow_vmm_host_swapped=True`), never emit
    # unmapped CUDA VA views for CoW `cfg_text` / aliasing `cfg_img` branches pointing into `main_ctx`.
    if allow_vmm_host_swapped and _cache_is_swapped(session.main_pkv):
        for branch_name, branch_ctx in named_items[1:]:
            b_pkv = branch_ctx.get("past_key_values")
            if b_pkv is not None and not callable(getattr(b_pkv, "collect_direct_stream_views", None)):
                if branch_name == "cfg_text" or session._pkv_aliases_main(b_pkv):
                    raise NeedsMainThreadRecomputeError(f"vmm_direct_swapped_{branch_name}_unmapped_va")

    sections: dict[str, Any] = {}
    all_views: list[Any] = []
    offset_bytes = 0
    for name, c in named_items:
        m, vs = _collect_kv_context_views(c, target_dev, allow_vmm_host_swapped=allow_vmm_host_swapped)
        nb = int(m["total_bytes"])
        sections[name] = {"meta": m, "offset": offset_bytes, "nbytes": nb}
        if nb > 0:
            all_views.extend(vs)
            offset_bytes += nb

    image_sections: dict[str, Any] = {}
    if session.last_img_u8 is not None and torch.is_tensor(session.last_img_u8):
        u8_c = session.last_img_u8.detach()
        if u8_c.device != target_dev or u8_c.dtype != torch.uint8 or not u8_c.is_contiguous():
            u8_c = u8_c.to(device=target_dev, dtype=torch.uint8).contiguous()
        nb = int(u8_c.numel())
        image_sections["last_img_u8"] = {"shape": list(u8_c.shape), "offset": offset_bytes, "nbytes": nb}
        if nb > 0:
            all_views.append(u8_c.reshape(-1))
            offset_bytes += nb
    elif session.last_img_pil is not None:
        arr = np.array(session.last_img_pil.convert("RGB"), dtype=np.uint8, copy=True)
        pil_u8 = torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device=target_dev, dtype=torch.uint8)
        nb = int(pil_u8.numel())
        image_sections["last_img_pil_u8"] = {"shape": list(pil_u8.shape), "offset": offset_bytes, "nbytes": nb}
        if nb > 0:
            all_views.append(pil_u8.reshape(-1))
            offset_bytes += nb

    replay_wire = _encode_wire_replay_events(session.replay_events)
    meta = {
        "total_bytes": int(offset_bytes),
        "logical_bytes": int(offset_bytes),
        "cfg_text_prefix_len": session.cfg_text_prefix_len,
        "cfg_text_ropes": list(cfg_text_ctx["ropes"]) if (has_cfg_text and cfg_text_ctx is not None) else None,
        "cfg_text_kv_lens": list(cfg_text_ctx["kv_lens"]) if (has_cfg_text and cfg_text_ctx is not None) else None,
        "include_cfg_text_dup": bool(include_cfg_text_dup),
        "pending_vae_only_paths": list(session.pending_vae_only_paths),
        **({"replay_events": replay_wire} if replay_wire else {}),
        **({"last_dit_cfg_split_idx": int(session._last_dit_cfg_split_idx)} if int(session._last_dit_cfg_split_idx) >= 0 else {}),
        **({"last_dit_prompt": str(session._last_dit_prompt)} if session._last_dit_prompt is not None else {}),
        **defer_meta,
        "sections": sections,
        "image_sections": image_sections,
    }
    return meta, all_views


def pack_bagel_multi_context(session: BagelSessionContext, include_cfg_text_dup: bool, device: Any) -> PackedTransferState:
    import torch

    meta, views = collect_bagel_stream_views(session, include_cfg_text_dup=include_cfg_text_dup, device=device)
    total_b = int(meta["total_bytes"])
    flat = torch.empty((total_b,), dtype=torch.uint8, device=torch.device(device))
    if total_b > 0:
        copy_views_to_chunk(views, 0, flat)
    return PackedTransferState(meta=meta, payload=flat, logical_bytes=total_b)


def _prealloc_kv_context_views(meta: dict[str, Any], cache_factory: Callable[[int], Any], device: Any) -> tuple[dict[str, Any], list[Any]]:
    import torch

    pkv = cache_factory(int(meta["num_layers"]))
    has_prealloc = callable(getattr(pkv, "prealloc_layer_tensor", None))
    target_dev = torch.device(device)
    views: list[Any] = []
    try:
        for lidx, spec in enumerate(meta["layers"]):
            if spec is None:
                continue
            k_shape, v_shape, dt_name = spec
            dtype = getattr(torch, dt_name)
            if has_prealloc:
                k_t = pkv.prealloc_layer_tensor("k", lidx, tuple(int(d) for d in k_shape), dtype)
                v_t = pkv.prealloc_layer_tensor("v", lidx, tuple(int(d) for d in v_shape), dtype)
            else:
                k_t = torch.empty(tuple(int(d) for d in k_shape), dtype=dtype, device=target_dev)
                v_t = torch.empty(tuple(int(d) for d in v_shape), dtype=dtype, device=target_dev)
                pkv.key_cache[lidx], pkv.value_cache[lidx] = k_t, v_t
            views.extend((k_t.view(torch.uint8).reshape(-1), v_t.view(torch.uint8).reshape(-1)))
    except BaseException:
        if callable(getattr(pkv, "close", None)):
            pkv.close()
        raise
    return {"kv_lens": list(meta["kv_lens"]), "ropes": list(meta["ropes"]), "past_key_values": pkv}, views


def prealloc_bagel_stream_recv(
    meta: dict[str, Any],
    main_cache_factory: Callable[[int], Any],
    aux_cache_factory: Callable[[int], Any],
    device: Any,
) -> tuple[dict[str, Any], list[Any]]:
    """Pre-map all destination KV & image tensors before chunked NCCL receive (zero allocations inside NCCL loop)."""
    import torch

    target_dev, sections = torch.device(device), meta["sections"]
    main_ctx = cfg_text_ctx = cfg_img_ctx = None
    all_views: list[Any] = []
    try:
        main_ctx, m_views = _prealloc_kv_context_views(sections["main"]["meta"], main_cache_factory, target_dev)
        if callable(getattr(main_ctx.get("past_key_values"), "mark_active", None)):
            main_ctx["past_key_values"].mark_active()
        all_views.extend(m_views)
        if "cfg_text" in sections:
            cfg_text_ctx, ct_views = _prealloc_kv_context_views(sections["cfg_text"]["meta"], aux_cache_factory, target_dev)
            all_views.extend(ct_views)
        if "cfg_img" in sections:
            cfg_img_ctx, ci_views = _prealloc_kv_context_views(sections["cfg_img"]["meta"], aux_cache_factory, target_dev)
            all_views.extend(ci_views)

        last_img_u8 = last_img_pil_u8 = None
        img_secs = meta.get("image_sections") or {}
        for key in ("last_img_u8", "last_img_pil_u8"):
            if key in img_secs:
                ten = torch.empty(tuple(int(d) for d in img_secs[key]["shape"]), dtype=torch.uint8, device=target_dev)
                if int(ten.numel()) > 0:
                    all_views.append(ten.reshape(-1))
                if key == "last_img_u8":
                    last_img_u8 = ten
                else:
                    last_img_pil_u8 = ten
                break
    except BaseException:
        for c in (main_ctx, cfg_text_ctx, cfg_img_ctx):
            _close_ctx_vmm_if_any(c)
        raise
    return {"main_ctx": main_ctx, "cfg_text_ctx": cfg_text_ctx, "cfg_img_ctx": cfg_img_ctx, "last_img_u8": last_img_u8, "last_img_pil_u8": last_img_pil_u8}, all_views


def finalize_bagel_stream_recv(
    partial: dict[str, Any],
    meta: dict[str, Any],
    aux_cache_factory: Callable[[int], Any],
    use_cow_rebind: bool,
) -> BagelSessionContext:
    """Finalize pre-allocated or unpacked tensors into a live `BagelSessionContext` restoring CoW branches & PIL state."""
    main_ctx, cfg_text_ctx, cfg_img_ctx = partial["main_ctx"], partial.get("cfg_text_ctx"), partial.get("cfg_img_ctx")
    prefix_len = int(meta.get("cfg_text_prefix_len", 0))
    if cfg_text_ctx is not None:
        if use_cow_rebind:
            rebound = rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])
            if rebound > 0:
                _register_cow_child_if_supported(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"], rebound)
    elif prefix_len > 0:
        cfg_text_ctx = cow_fork_context(
            main_ctx,
            prefix_len=prefix_len,
            cache_factory=aux_cache_factory,
            ropes=meta.get("cfg_text_ropes"),
            kv_lens=meta.get("cfg_text_kv_lens"),
            clone_slices=(not use_cow_rebind),
        )
        if use_cow_rebind and cfg_text_ctx is not None:
            _register_cow_child_if_supported(main_ctx["past_key_values"], cfg_text_ctx.get("past_key_values"), prefix_len)

    last_img_pil = None
    pil_u8 = partial.get("last_img_pil_u8")
    if pil_u8 is not None:
        from PIL import Image

        last_img_pil = Image.fromarray(pil_u8.detach().cpu().numpy().transpose(1, 2, 0))

    return BagelSessionContext(
        main_ctx=main_ctx,
        cfg_text_ctx=cfg_text_ctx,
        cfg_img_ctx=cfg_img_ctx,
        cfg_text_prefix_len=prefix_len,
        pending_deferral=PendingDitDeferral.from_meta(meta),
        pending_vae_only_paths=[str(p) for p in (meta.get("pending_vae_only_paths") or [])],
        last_img_u8=partial.get("last_img_u8"),
        last_img_pil=last_img_pil,
        replay_events=_decode_wire_replay_events(meta),
        last_dit_cfg_split_idx=int(meta.get("last_dit_cfg_split_idx", -1)),
        last_dit_prompt=(str(meta["last_dit_prompt"]) if meta.get("last_dit_prompt") is not None else None),
    )


def unpack_bagel_multi_context(
    meta: dict[str, Any],
    flat_u8: Any,
    main_cache_factory: Callable[[int], Any],
    aux_cache_factory: Callable[[int], Any],
    use_cow_rebind: bool,
) -> BagelSessionContext:
    """Unpack wire metadata + buffer into a `BagelSessionContext` restoring CoW prefix & loopback image state."""
    sections = meta["sections"]

    def _unpack_sec(name: str, factory: Callable[[int], Any]) -> dict[str, Any] | None:
        if name not in sections:
            return None
        s = sections[name]
        return unpack_bagel_kv_context(s["meta"], flat_u8[s["offset"] : s["offset"] + s["nbytes"]], factory)

    img_secs = meta.get("image_sections") or {}
    last_img_u8 = last_img_pil_u8 = None
    if "last_img_u8" in img_secs:
        isec = img_secs["last_img_u8"]
        last_img_u8 = flat_u8[int(isec["offset"]) : int(isec["offset"]) + int(isec["nbytes"])].reshape(isec["shape"]).clone()
    elif "last_img_pil_u8" in img_secs:
        isec = img_secs["last_img_pil_u8"]
        last_img_pil_u8 = flat_u8[int(isec["offset"]) : int(isec["offset"]) + int(isec["nbytes"])].reshape(isec["shape"])

    main_ctx = cfg_text_ctx = cfg_img_ctx = None
    try:
        main_ctx = _unpack_sec("main", main_cache_factory)
        cfg_text_ctx = _unpack_sec("cfg_text", aux_cache_factory)
        cfg_img_ctx = _unpack_sec("cfg_img", aux_cache_factory)
        partial = {
            "main_ctx": main_ctx,
            "cfg_text_ctx": cfg_text_ctx,
            "cfg_img_ctx": cfg_img_ctx,
            "last_img_u8": last_img_u8,
            "last_img_pil_u8": last_img_pil_u8,
        }
        return finalize_bagel_stream_recv(partial, meta, aux_cache_factory, use_cow_rebind)
    except BaseException:
        for c in (main_ctx, cfg_text_ctx, cfg_img_ctx):
            _close_ctx_vmm_if_any(c)
        raise


__all__ = [
    "BagelSessionContext",
    "NeedsMainThreadRecomputeError",
    "PendingDitDeferral",
    "SpeculativeLoopbackCache",
    "_CachedVaeEncodeProxy",
    "_NeedsMainThreadRecomputeError",
    "_cache_is_swapped",
    "_cache_seq_len",
    "_close_ctx_vmm_if_any",
    "_collect_kv_context_views",
    "_dedup_pkv_bytes",
    "_one_shot_vit_cache",
    "_peek_layer_kv",
    "_tensor_logical_bytes",
    "_truncate_bagel_cache",
    "bagel_ctx_nbytes",
    "collect_bagel_stream_views",
    "copy_chunk_to_views",
    "copy_views_to_chunk",
    "finalize_bagel_stream_recv",
    "pack_bagel_kv_context",
    "pack_bagel_multi_context",
    "prealloc_bagel_stream_recv",
    "unpack_bagel_kv_context",
    "unpack_bagel_multi_context",
]
