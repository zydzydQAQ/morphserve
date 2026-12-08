"""Single permanent, mode-aware execution coordinator for `BagelPipeline` (`gen` + packed `[B, D]` `und` AR)."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Sequence

from morphserve.kernels import (
    MAX_BATCH_INVARIANT_M,
    SharedPrefixCache,
    apply_batch_invariant_linear,
    apply_batch_invariant_mlp,
    apply_batch_invariant_rmsnorm,
    batch_invariant_linear,
    batch_invariant_rmsnorm,
    env_batch_invariant_decode_enabled,
    extract_linear_weight_bias,
    extract_rmsnorm_weight_eps,
    shared_prefix_cfg_attention,
)
from morphserve.vmm import VmmNaiveCache

try:
    from morphserve.vmm.oom import is_oom_exception as _vmm_is_oom_exception
except ImportError:
    _vmm_is_oom_exception = None  # type: ignore[assignment]


def _is_interceptor_oom(exc: BaseException) -> bool:
    if _vmm_is_oom_exception is not None:
        try:
            if _vmm_is_oom_exception(exc):
                return True
        except Exception:
            pass
    if isinstance(exc, MemoryError) or type(exc).__name__ in ("OutOfMemoryError", "VmmOutOfMemoryError"):
        return True
    low = str(exc).lower()
    return any(
        tok in low
        for tok in (
            "out of memory",
            "out of vmm memory",
            "cudaerrormemoryallocation",
            "cuda_error_out_of_memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
        )
    )


def _unpack_add_bias(res: Any) -> Any:
    """Unpack `(out, bias)` tuples from linear wrappers and add non-None `bias` (`skip_bias_add=True`)."""
    if isinstance(res, tuple):
        out, bias = res[0], res[1]
        if bias is not None:
            if hasattr(out, "dtype") and hasattr(bias, "dtype") and bias.dtype != out.dtype and hasattr(bias, "to"):
                return out + bias.to(dtype=out.dtype)
            return out + bias
        return out
    return res


@dataclass
class _FallbackNavitOutput:
    packed_query_sequence: Any
    past_key_values: Any


_CACHED_NAVIT_OUTPUT_CLS: type | None = None
_CACHED_NAIVE_CACHE_CLS: type | None = None
_NAIVE_MERGE_HOOK_INSTALLED: bool = False


def reset_bagel_type_cache() -> None:
    """Clear cached BAGEL output/cache type factories and merge-hook flag."""
    global _CACHED_NAVIT_OUTPUT_CLS, _CACHED_NAIVE_CACHE_CLS, _NAIVE_MERGE_HOOK_INSTALLED
    _CACHED_NAVIT_OUTPUT_CLS = None
    _CACHED_NAIVE_CACHE_CLS = None
    _NAIVE_MERGE_HOOK_INSTALLED = False


def _resolve_cached_bagel_types() -> tuple[type, type]:
    global _CACHED_NAVIT_OUTPUT_CLS, _CACHED_NAIVE_CACHE_CLS
    if _CACHED_NAVIT_OUTPUT_CLS is None or _CACHED_NAIVE_CACHE_CLS is None:
        from morphserve.models.vllm_omni_quarantine import resolve_bagel_types

        types = resolve_bagel_types()
        _CACHED_NAVIT_OUTPUT_CLS = types.navit_output_cls
        _CACHED_NAIVE_CACHE_CLS = types.naive_cache_cls
    return _CACHED_NAVIT_OUTPUT_CLS, _CACHED_NAIVE_CACHE_CLS


def _make_navit_output(seq: Any, pkv: Any) -> Any:
    cls = _CACHED_NAVIT_OUTPUT_CLS
    if cls is None:
        cls, _ = _resolve_cached_bagel_types()
    return cls(packed_query_sequence=seq, past_key_values=pkv)


def _make_empty_naive_cache(num_layers: int) -> Any:
    cls = _CACHED_NAIVE_CACHE_CLS
    if cls is None:
        _, cls = _resolve_cached_bagel_types()
    return cls(num_layers)


DEFAULT_CFG_BRANCH_NAMES: tuple[str, ...] = ("main", "cfg_text", "cfg_img")


@dataclass(frozen=True)
class QuantumBoundaryInfo:
    """Metadata delivered to preemption callbacks after every atomic DiT quantum."""

    step_idx: int
    layer_idx: int
    num_layers: int
    branch_idx: int
    num_branches: int
    branch_name: str
    sub_block: str  # "grouped_layer" | "branch_layer" | "attn" | "mlp"
    next_sub_block: str  # "grouped_layer" | "branch_layer" | "attn" | "mlp" | "step_end"
    is_step_end: bool
    cuda_events: tuple[Any, Any] | None = None


def _branch_label(branch_idx: int) -> str:
    if 0 <= branch_idx < len(DEFAULT_CFG_BRANCH_NAMES):
        return DEFAULT_CFG_BRANCH_NAMES[branch_idx]
    return f"branch_{branch_idx}"


def _get_cache_entry(slot_map: Any, layer_idx: int) -> Any:
    if slot_map is None:
        return None
    if isinstance(slot_map, dict):
        return slot_map.get(layer_idx)
    return slot_map[layer_idx] if 0 <= layer_idx < len(slot_map) else None


def _split_tensor_with_zeros(tensor: Any, lengths: Sequence[int]) -> list[Any]:
    out: list[Any] = []
    offset = 0
    for ln in lengths:
        li = int(ln)
        if li > 0:
            out.append(tensor[offset : offset + li])
            offset += li
        else:
            out.append(None)
    return out


def split_merged_naive_cache(
    past_key_values: Any | None,
    *,
    num_branches: int,
    num_layers: int,
) -> list[Any]:
    """Split a merged CFG `NaiveCache` (or `SharedPrefixCache`) into zero-copy per-branch caches."""
    nb = max(1, int(num_branches))
    if past_key_values is None:
        return [None] * nb
    if nb == 1:
        return [past_key_values]

    if hasattr(past_key_values, "shared_prefix_k") and hasattr(past_key_values, "branch_suffix_k"):
        import torch

        shared_set = set(getattr(past_key_values, "shared_branch_ids", ()))
        caches = [_make_empty_naive_cache(num_layers) for _ in range(nb)]
        for lidx in range(num_layers):
            kp = past_key_values.shared_prefix_k[lidx]
            vp = past_key_values.shared_prefix_v[lidx]
            for b in range(nb):
                ks = past_key_values.branch_suffix_k[b][lidx]
                vs = past_key_values.branch_suffix_v[b][lidx]
                k_parts = []
                v_parts = []
                if b in shared_set and kp is not None and int(kp.shape[0]) > 0:
                    k_parts.append(kp)
                    v_parts.append(vp)
                if ks is not None and int(ks.shape[0]) > 0:
                    k_parts.append(ks)
                    v_parts.append(vs)
                if k_parts:
                    kb = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
                    vb = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)
                    caches[b].key_cache[lidx] = kb
                    caches[b].value_cache[lidx] = vb
        for b in range(nb):
            k0 = _get_cache_entry(caches[b].key_cache, 0)
            caches[b].key_values_lens = [int(k0.shape[0]) if k0 is not None else 0]
        return caches

    caches = [_make_empty_naive_cache(num_layers) for _ in range(nb)]
    kv_lens_raw = getattr(past_key_values, "key_values_lens", None)
    kv_lens: list[int] | None = [int(x) for x in kv_lens_raw] if kv_lens_raw is not None else None

    for lidx in range(num_layers):
        ck = _get_cache_entry(past_key_values.key_cache, lidx)
        cv = _get_cache_entry(past_key_values.value_cache, lidx)
        if ck is None or cv is None:
            continue
        eff_lens = [int(ck.shape[0]) // nb] * nb if kv_lens is None else kv_lens
        k_slices = _split_tensor_with_zeros(ck, eff_lens)
        v_slices = _split_tensor_with_zeros(cv, eff_lens)
        for b in range(nb):
            caches[b].key_cache[lidx] = k_slices[b]
            caches[b].value_cache[lidx] = v_slices[b]

    for b in range(nb):
        if kv_lens is not None and b < len(kv_lens):
            caches[b].key_values_lens = [int(kv_lens[b])]
        else:
            k0 = _get_cache_entry(caches[b].key_cache, 0)
            caches[b].key_values_lens = [int(k0.shape[0]) if k0 is not None else 0]
    return caches


def _run_moe_gen_attn_block(
    decoder_layer: Any,
    hidden: Any,
    *,
    query_lens: Any,
    pos_emb: Any,
    past_key_values: Any,
    update_past_key_values: bool,
    is_causal: bool,
    text_indices: Any,
    vae_indices: Any,
) -> tuple[Any, Any]:
    """Exact Attention residual block for MoT `gen` decoder layers."""
    residual = hidden
    normed = decoder_layer.input_layernorm(hidden, text_indices, vae_indices)
    attn_out, past_key_values = decoder_layer.self_attn(
        packed_query_sequence=normed,
        query_lens=query_lens,
        packed_query_position_embeddings=pos_emb,
        past_key_values=past_key_values,
        update_past_key_values=update_past_key_values,
        is_causal=is_causal,
        mode="gen",
        packed_vae_token_indexes=vae_indices,
        packed_text_indexes=text_indices,
    )
    return residual + attn_out, past_key_values


def _run_moe_gen_mlp_block(
    decoder_layer: Any,
    hidden: Any,
    *,
    text_indices: Any,
    vae_indices: Any,
) -> Any:
    """Exact MoT MLP residual block for MoT `gen` decoder layers (preserves `hidden.dtype`)."""
    import torch

    residual = hidden
    target_dtype = hidden.dtype
    packed_normed = decoder_layer.post_attention_layernorm(hidden, text_indices, vae_indices).to(target_dtype)
    mlp_out = torch.zeros_like(hidden, dtype=target_dtype)
    mlp_out[text_indices] = decoder_layer.mlp(packed_normed[text_indices]).to(target_dtype)
    mlp_out[vae_indices] = decoder_layer.mlp_moe_gen(packed_normed[vae_indices]).to(target_dtype)
    return residual + mlp_out


def _sync_cuda_if_present(device: Any = None) -> None:
    """Synchronize the current compute CUDA stream without stalling background VMM H2D/swap streams."""
    try:
        import torch

        if torch.cuda.is_available():
            if device is None:
                torch.cuda.current_stream().synchronize()
            elif getattr(device, "type", None) == "cuda" or (isinstance(device, str) and device.startswith("cuda")):
                torch.cuda.current_stream(device).synchronize()
    except ImportError:
        pass


def _sdpa_4d(q: Any, k: Any, v: Any, *, scale: float, enable_gqa: bool, attn_mask: Any = None) -> Any:
    import torch.nn.functional as F

    out = F.scaled_dot_product_attention(
        q.unsqueeze(0).permute(0, 2, 1, 3),
        k.unsqueeze(0).permute(0, 2, 1, 3),
        v.unsqueeze(0).permute(0, 2, 1, 3),
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return out.permute(0, 2, 1, 3)


def _split_cat_branches(text_t: Any, vae_t: Any, text_per: int, vae_per: int, num_branches: int) -> list[Any]:
    import torch

    return [
        torch.cat([t, vx], dim=0)
        for t, vx in zip(text_t.split([text_per] * num_branches), vae_t.split([vae_per] * num_branches))
    ]


_ACTIVE_CFG_INTERCEPTOR: ContextVar["BagelExecutionInterceptor | None"] = ContextVar("_ACTIVE_CFG_INTERCEPTOR", default=None)
_ORIG_NAIVE_MERGE: Any = None


def _ensure_contextvar_naive_merge_hook() -> None:
    """Install one idempotent ContextVar-dispatched merge hook on `NaiveCache` (no cross-instance clobber)."""
    global _NAIVE_MERGE_HOOK_INSTALLED
    if _NAIVE_MERGE_HOOK_INSTALLED:
        return
    from morphserve.models.vllm_omni_quarantine import (
        ensure_cfg_attn_providers_registered,
        install_naive_cache_merge_hook,
    )

    ensure_cfg_attn_providers_registered()
    _resolve_cached_bagel_types()

    def _dispatch(caches: Sequence[Any], orig_merge: Callable[[Sequence[Any]], Any]) -> Any:
        ic = _ACTIVE_CFG_INTERCEPTOR.get()
        if ic is None or not ic._cfg_active or len(caches) < 2:
            return orig_merge(caches)
        sp = SharedPrefixCache.from_branch_caches(caches, min_shared_tokens=ic.cfg_min_shared_tokens, verify_all_layers=True)
        ic.merge_calls += 1
        ic.last_shared_prefix_len = sp.shared_prefix_len
        ic.max_shared_prefix_len = max(ic.max_shared_prefix_len, sp.shared_prefix_len)
        ic.last_unique_kv_tokens = sp.unique_kv_tokens
        ic.last_naive_kv_tokens = sp.naive_kv_tokens
        ic.last_padded_naive_kv_tokens = sp.padded_naive_kv_tokens
        return sp

    install_naive_cache_merge_hook(_dispatch)
    _NAIVE_MERGE_HOOK_INSTALLED = True


def _resolve_bi_linear_spec(mod: Any) -> tuple[Any, Any | None, bool] | None:
    if mod is None or int(getattr(mod, "tp_size", 1) or 1) > 1:
        return None
    wb = extract_linear_weight_bias(mod)
    if wb is None:
        return None
    w, b = wb
    return w, b, bool(getattr(mod, "skip_bias_add", False))


def _resolve_bi_mlp_spec(mlp_mod: Any) -> tuple[Any, ...] | None:
    if mlp_mod is None:
        return None
    act_fn = getattr(mlp_mod, "act_fn", None)
    if not callable(act_fn):
        return None
    down = getattr(mlp_mod, "down_proj", None)
    down_spec = _resolve_bi_linear_spec(down)
    if down_spec is None:
        return None
    gate_up = getattr(mlp_mod, "gate_up_proj", None)
    if gate_up is not None:
        gu_spec = _resolve_bi_linear_spec(gate_up)
        if gu_spec is not None:
            return ("A", gu_spec, act_fn, down_spec)
    gate = getattr(mlp_mod, "gate_proj", None)
    up = getattr(mlp_mod, "up_proj", None)
    if gate is not None and up is not None:
        gate_spec = _resolve_bi_linear_spec(gate)
        up_spec = _resolve_bi_linear_spec(up)
        if gate_spec is not None and up_spec is not None:
            return ("B", gate_spec, up_spec, act_fn, down_spec)
    return None


def _run_bi_linear_spec(
    mod: Any,
    spec: tuple[Any, Any | None, bool] | None,
    x: Any,
    *,
    return_tuple: bool,
) -> Any:
    if spec is None:
        return mod(x)
    w, b, skip_bias = spec
    if hasattr(x, "dtype") and hasattr(w, "dtype") and x.dtype != w.dtype and hasattr(x, "to"):
        x = x.to(w.dtype)
    eff_bias = None if skip_bias else b
    out = batch_invariant_linear(x, w, eff_bias)
    if return_tuple:
        return out, (b if skip_bias else None)
    return _unpack_add_bias((out, b)) if skip_bias else out


def _run_bi_rmsnorm_spec(norm_mod: Any, we: tuple[Any, float] | None, x: Any) -> Any:
    if we is None:
        return norm_mod(x)
    w, eps = we
    if hasattr(x, "shape") and hasattr(w, "shape") and int(x.shape[-1]) != int(w.shape[0]):
        return norm_mod(x)
    return batch_invariant_rmsnorm(x, w, eps=eps)


_UNSET_SPEC: Any = object()


class BagelExecutionInterceptor:
    """Permanent per-pipeline coordinator owning `gen` pager/EDF/CFG hooks & packed `[B, D]` `und` AR fast-paths."""

    def __init__(self, pipeline: Any, *, batch_invariant_decode: bool | None = None) -> None:
        self.pipeline, self.bagel = pipeline, pipeline.bagel
        self.lm_model = pipeline.bagel.language_model.model
        self.device = getattr(pipeline, "device", None)

        self.pager: Any = None
        self._active_scheduler: Any = None
        self._step0_release_cb: Callable[[], None] | None = None
        self._step0_done = self._installed = False
        self._gen_depth = 0
        self._orig_lm_forward: Any = None
        self._orig_bagel_forward: Any = None
        self._orig_forward_unds: list[tuple[Any, Any]] = []

        self._cfg_enabled = self._cfg_active = self._cfg_hooks_installed = False
        self.cfg_min_shared_tokens = 32
        self.cfg_allow_cascade_split = True
        self._cfg_branch_granularity: str | None = None
        self._cfg_branch_on_quantum: Callable[[QuantumBoundaryInfo], None] | None = None
        self._cfg_branch_on_step: Callable[[int], None] | None = None
        self._cfg_branch_record_events: bool = False
        self._cfg_branch_step_idx: int = 0
        self._orig_forward_gens: list[tuple[Any, Any]] = []
        self._direct_ws_cache: dict[tuple[Any, Any], dict[str, Any]] = {}
        self._cu_seqlens_cache: dict[tuple[Any, tuple[int, ...]], Any] = {}
        self._attn_meta_cache: dict[tuple[Any, tuple[int, ...]], Any] = {}
        self._o_proj_idx_cache: dict[tuple[Any, int, int], tuple[Any, Any]] = {}
        self._supports_packed_ar_cache: tuple[tuple[int, int, int, int, int, int], bool] | None = None
        self._ar_layer_plan_cache: tuple[tuple[int, int, int, int, int, int], list[tuple[Any, ...]], tuple[Any, Any]] | None = None
        self.batch_invariant_decode: bool = (
            env_batch_invariant_decode_enabled() if batch_invariant_decode is None else bool(batch_invariant_decode)
        )
        self.reset_cfg_telemetry()
        self.reset_ar_telemetry()

    def invalidate_ar_cache(self) -> None:
        """Clear cached per-layer AR projection/RMSNorm descriptors and packed-AR support flag."""
        self._supports_packed_ar_cache = None
        self._ar_layer_plan_cache = None

    def rebind(self) -> None:
        """Re-resolve model attributes and clear cached static AR descriptors after pipeline/weight changes."""
        self.bagel = self.pipeline.bagel
        self.lm_model = self.pipeline.bagel.language_model.model
        self.device = getattr(self.pipeline, "device", None)
        self.invalidate_ar_cache()

    def set_batch_invariant_decode(self, enabled: bool) -> None:
        """Enable or disable Innovation 1 decode-only batch-invariant GEMMs for `B=1..16` AR decode."""
        self.batch_invariant_decode = bool(enabled)

    def reset_ar_telemetry(self) -> None:
        self.batch_invariant_gemm_calls = 0
        self.ar_q1_fast_attn_calls = self.ar_vmm_inplace_appends = 0
        self.ar_batched_step_calls = self.ar_batched_tokens_total = self.max_ar_batch_width_seen = 0
        self.sublayer_split_layers = 0

    def reset_cfg_telemetry(self) -> None:
        self.merge_calls = self.shared_attn_calls = self.cascade_split_calls = self.unpadded_single_branch_calls = 0
        self.last_shared_prefix_len = self.max_shared_prefix_len = 0
        self.last_unique_kv_tokens = self.last_naive_kv_tokens = self.last_padded_naive_kv_tokens = 0

    def clear_workspace_caches(self) -> None:
        self._direct_ws_cache.clear()
        self._cu_seqlens_cache.clear()
        self._attn_meta_cache.clear()
        self._o_proj_idx_cache.clear()
        self.invalidate_ar_cache()
        SharedPrefixCache.clear_memo()

    @classmethod
    def for_pipeline(cls, pipeline: Any) -> "BagelExecutionInterceptor":
        existing = getattr(pipeline, "_morphserve_interceptor", None)
        if isinstance(existing, cls):
            existing.install()
            return existing
        inst = cls(pipeline)
        inst.install()
        setattr(pipeline, "_morphserve_interceptor", inst)
        return inst

    @property
    def is_gen_compute_active(self) -> bool:
        sched = self._active_scheduler
        return (self._gen_depth > 0) and (not bool(sched is not None and getattr(sched, "in_ar_yield", False)))

    @property
    def cfg_enabled(self) -> bool:
        return self._cfg_enabled

    def bind_pager(self, pager: Any | None) -> None:
        self.pager = pager
        if pager is not None and hasattr(pager, "set_wait_gate"):
            pager.set_wait_gate(lambda: self.is_gen_compute_active)

    def _wait_pager_layer(self, layer_idx: int, *, force_even_with_hooks: bool = False) -> None:
        pager = self.pager
        if pager is None:
            return
        wait_fn = getattr(pager, "wait_layer_if_needed", None)
        if not callable(wait_fn):
            return
        pager_hooks = bool(getattr(getattr(pager, "spec", None), "install_module_hooks", False))
        if force_even_with_hooks:
            wait_fn(layer_idx, "forward" if pager_hooks else "interceptor_gen")
        elif not pager_hooks:
            wait_fn(layer_idx, "interceptor_gen")

    def _install_cfg_gen_hooks(self) -> None:
        if self._cfg_hooks_installed:
            return
        _ensure_contextvar_naive_merge_hook()
        ic = self
        for layer in getattr(self.lm_model, "layers", None) or []:
            attn_mod = getattr(layer, "self_attn", None)
            orig_fwd_gen = getattr(attn_mod, "_forward_gen", None) if attn_mod is not None else None
            if not callable(orig_fwd_gen):
                continue
            self._orig_forward_gens.append((attn_mod, orig_fwd_gen))

            def _make_fwd_gen(mod: Any, orig_fn: Any):
                def _wrapped_forward_gen(
                    packed_query_sequence: Any,
                    query_lens: Any,
                    packed_query_position_embeddings: Any,
                    past_key_values: Any,
                    packed_vae_token_indexes: Any,
                    packed_text_indexes: Any,
                    update_past_key_values: bool = False,
                ) -> tuple[Any, Any]:
                    active_ic = _ACTIVE_CFG_INTERCEPTOR.get()
                    use_cfg = (active_ic is ic or (active_ic is None and ic._cfg_active)) and ic._cfg_active
                    if (
                        not use_cfg
                        or not isinstance(past_key_values, SharedPrefixCache)
                        or update_past_key_values
                        or (callable(getattr(mod, "_is_sp_active", None)) and mod._is_sp_active())
                    ):
                        return orig_fn(
                            packed_query_sequence=packed_query_sequence,
                            query_lens=query_lens,
                            packed_query_position_embeddings=packed_query_position_embeddings,
                            past_key_values=past_key_values,
                            packed_vae_token_indexes=packed_vae_token_indexes,
                            packed_text_indexes=packed_text_indexes,
                            update_past_key_values=update_past_key_values,
                        )

                    import torch

                    t_idx, v_idx = packed_text_indexes, packed_vae_token_indexes
                    packed_query_sequence = packed_query_sequence.to(torch.bfloat16)
                    qkv = _unpack_add_bias(mod.qkv_proj(packed_query_sequence, t_idx, v_idx))
                    q, k, v = qkv.split([mod.q_size, mod.kv_size, mod.kv_size], dim=-1)
                    q = mod.q_norm(q.view(-1, mod.num_heads, mod.head_dim).to(torch.float32), t_idx, v_idx)
                    k = mod.k_norm(k.view(-1, mod.num_kv_heads, mod.head_dim).to(torch.float32), t_idx, v_idx)
                    v = v.view(-1, mod.num_kv_heads, mod.head_dim).to(torch.bfloat16)

                    cos, sin = [x[..., : mod.head_dim // 2] for x in packed_query_position_embeddings]
                    q = mod.rotary_op(q.to(cos.dtype).unsqueeze(0), cos, sin).squeeze(0).to(torch.bfloat16)
                    k = mod.rotary_op(k.to(cos.dtype).unsqueeze(0), cos, sin).squeeze(0).to(torch.bfloat16)

                    num_b = len(query_lens)
                    text_per, vae_per = q[t_idx].shape[0] // num_b, q[v_idx].shape[0] // num_b
                    q_list = _split_cat_branches(q[t_idx], q[v_idx], text_per, vae_per, num_b)
                    k_loc_list = _split_cat_branches(k[t_idx], k[v_idx], text_per, vae_per, num_b)
                    v_loc_list = _split_cat_branches(v[t_idx], v[v_idx], text_per, vae_per, num_b)

                    lidx, call_stats = mod.layer_idx, {}
                    branch_outs = shared_prefix_cfg_attention(
                        q_list=q_list,
                        k_loc_list=k_loc_list,
                        v_loc_list=v_loc_list,
                        k_prefix=past_key_values.shared_prefix_k[lidx],
                        v_prefix=past_key_values.shared_prefix_v[lidx],
                        shared_branch_ids=past_key_values.shared_branch_ids,
                        k_suffix_list=[past_key_values.branch_suffix_k[b][lidx] for b in range(num_b)],
                        v_suffix_list=[past_key_values.branch_suffix_v[b][lidx] for b in range(num_b)],
                        sm_scale=1.0 / math.sqrt(mod.head_dim),
                        attn_noncausal=mod.attn_noncausal,
                        backend=("cascade_cfg" if ic.cfg_allow_cascade_split else "lossless_varlen"),
                        stats_out=call_stats,
                        direct_ws_cache=ic._direct_ws_cache,
                        cu_seqlens_cache=ic._cu_seqlens_cache,
                        attn_meta_cache=ic._attn_meta_cache,
                    )
                    if past_key_values.shared_prefix_len > 0:
                        ic.shared_attn_calls += 1
                        ic.cascade_split_calls += int(call_stats.get("cascade_split_executed", 0))
                    ic.unpadded_single_branch_calls += len(past_key_values.unshared_branch_ids)

                    attn_out = torch.stack(branch_outs, dim=0).reshape(num_b, -1, mod.q_size)
                    text_attn, vae_attn = attn_out[:, :text_per].reshape(-1, mod.q_size), attn_out[:, text_per:].reshape(-1, mod.q_size)
                    text_len, vae_len = text_attn.shape[0], vae_attn.shape[0]
                    local_packed = torch.cat([text_attn, vae_attn], dim=0)
                    o_key = (local_packed.device, int(text_len), int(vae_len))
                    cached_o = ic._o_proj_idx_cache.get(o_key)
                    if cached_o is None:
                        local_text_idx = torch.arange(text_len, device=local_packed.device)
                        local_vae_idx = torch.arange(text_len, text_len + vae_len, device=local_packed.device)
                        if len(ic._o_proj_idx_cache) >= 64:
                            ic._o_proj_idx_cache.clear()
                        ic._o_proj_idx_cache[o_key] = (local_text_idx, local_vae_idx)
                    else:
                        local_text_idx, local_vae_idx = cached_o
                    local_out = _unpack_add_bias(mod.o_proj(local_packed, local_text_idx, local_vae_idx))
                    full_out = local_out.new_zeros((packed_query_sequence.shape[0], mod.hidden_size))
                    full_out[t_idx], full_out[v_idx] = local_out[:text_len], local_out[text_len:]
                    return full_out, past_key_values

                return _wrapped_forward_gen

            attn_mod._forward_gen = _make_fwd_gen(attn_mod, orig_fwd_gen)
        self._cfg_hooks_installed = True

    def enable_shared_prefix_cfg(self, min_shared_tokens: int = 32, allow_cascade_split: bool = True) -> "BagelExecutionInterceptor":
        self.cfg_min_shared_tokens = int(min_shared_tokens)
        self.cfg_allow_cascade_split = bool(allow_cascade_split)
        self._cfg_enabled = True
        self._install_cfg_gen_hooks()
        return self

    @contextmanager
    def shared_prefix_cfg_scope(self, *, reset_stats: bool = True, allow_cascade_split: bool | None = None):
        if not self._cfg_hooks_installed:
            self._install_cfg_gen_hooks()
        if reset_stats:
            self.reset_cfg_telemetry()
        prev_active, prev_split = self._cfg_active, self.cfg_allow_cascade_split
        if allow_cascade_split is not None:
            self.cfg_allow_cascade_split = bool(allow_cascade_split)
        tok = _ACTIVE_CFG_INTERCEPTOR.set(self)
        self._cfg_active = True
        try:
            yield self
        finally:
            self._cfg_active, self.cfg_allow_cascade_split = prev_active, prev_split
            _ACTIVE_CFG_INTERCEPTOR.reset(tok)
            SharedPrefixCache.clear_memo()

    def _project_und_qkv_rope(
        self,
        attn_mod: Any,
        hidden: Any,
        cos_half: Any,
        sin_half: Any,
        *,
        num_rows: int = -1,
        use_batch_invariant: bool = False,
        qkv_spec: Any = _UNSET_SPEC,
    ) -> tuple[Any, Any, Any]:
        import torch

        if use_batch_invariant:
            if qkv_spec is _UNSET_SPEC:
                qkv_spec = _resolve_bi_linear_spec(attn_mod.qkv_proj)
            qkv = _unpack_add_bias(_run_bi_linear_spec(attn_mod.qkv_proj, qkv_spec, hidden, return_tuple=True))
            if qkv_spec is not None:
                self.batch_invariant_gemm_calls += 1
        else:
            qkv = _unpack_add_bias(attn_mod.qkv_proj(hidden))
        q, k, v = qkv.split([attn_mod.q_size, attn_mod.kv_size, attn_mod.kv_size], dim=-1)
        q = attn_mod.q_norm(q.view(num_rows, attn_mod.num_heads, attn_mod.head_dim).to(torch.float32))
        k = attn_mod.k_norm(k.view(num_rows, attn_mod.num_kv_heads, attn_mod.head_dim).to(torch.float32))
        v = v.view(num_rows, attn_mod.num_kv_heads, attn_mod.head_dim)
        q = attn_mod.rotary_op(q.to(cos_half.dtype).unsqueeze(0), cos_half, sin_half).squeeze(0)
        k = attn_mod.rotary_op(k.to(cos_half.dtype).unsqueeze(0), cos_half, sin_half).squeeze(0)
        return q.to(v.dtype), k.to(v.dtype), v

    def _append_cache_kv(
        self, cache: Any | None, layer_idx: int, k_new: Any, v_new: Any, *, update_past_key_values: bool = True
    ) -> tuple[Any, Any, int]:
        if cache is None:
            return k_new, v_new, 0
        if isinstance(cache, VmmNaiveCache):
            fk, fv = cache.append_kv(layer_idx, k_new, v_new, update_past_key_values=update_past_key_values)
            if update_past_key_values and cache.uses_vmm_backing:
                self.ar_vmm_inplace_appends += 1
            delta = 1 if getattr(k_new, "ndim", 3) == 2 else int(k_new.shape[0])
            return fk, fv, max(0, int(fk.shape[0]) - delta)

        import torch

        lidx = int(layer_idx)
        ck = cache.key_cache.get(lidx) if isinstance(cache.key_cache, dict) else cache.key_cache[lidx]
        cv = cache.value_cache.get(lidx) if isinstance(cache.value_cache, dict) else cache.value_cache[lidx]
        prev_len = int(ck.shape[0]) if ck is not None else 0
        fk, fv = (torch.cat([ck, k_new], dim=0), torch.cat([cv, v_new], dim=0)) if (ck is not None and prev_len > 0) else (k_new, v_new)
        if update_past_key_values:
            cache.key_cache[lidx], cache.value_cache[lidx] = fk, fv
        return fk, fv, prev_len

    def _ar_model_identity_key(self) -> tuple[int, int, int, int, int, int]:
        lm = self.lm_model
        lm_outer = getattr(self.bagel, "language_model", None)
        layers = getattr(lm, "layers", None)
        n_layers = len(layers) if layers is not None else 0
        first_layer = layers[0] if n_layers > 0 else None
        first_qkv = getattr(getattr(first_layer, "self_attn", None), "qkv_proj", None) if first_layer is not None else None
        lm_head = getattr(lm_outer, "lm_head", None) if lm_outer is not None else None
        return (id(lm), id(lm_outer), n_layers, id(first_layer), id(first_qkv), id(lm_head))

    def _supports_packed_ar_gemm(self) -> bool:
        mkey = self._ar_model_identity_key()
        cached = self._supports_packed_ar_cache
        if cached is not None and cached[0] == mkey:
            return cached[1]
        lm, lm_outer = self.lm_model, getattr(self.bagel, "language_model", None)
        layers = getattr(lm, "layers", None)
        if not (layers and hasattr(lm, "embed_tokens") and hasattr(lm, "rotary_emb") and hasattr(lm, "norm") and lm_outer is not None and callable(getattr(lm_outer, "lm_head", None))):
            ok = False
        else:
            f = layers[0]
            ok = (
                all(hasattr(f, a) for a in ("input_layernorm", "post_attention_layernorm", "mlp", "self_attn"))
                and hasattr(f.self_attn, "qkv_proj")
                and hasattr(f.self_attn, "o_proj")
            )
        self._supports_packed_ar_cache = (mkey, ok)
        return ok

    def _get_ar_layer_plan(self) -> tuple[list[tuple[Any, ...]], tuple[Any, Any]]:
        mkey = self._ar_model_identity_key()
        cached = self._ar_layer_plan_cache
        if cached is not None and cached[0] == mkey:
            return cached[1], cached[2]
        lm, lm_outer = self.lm_model, self.bagel.language_model
        layer_specs: list[tuple[Any, ...]] = []
        for decoder_layer in lm.layers:
            attn_mod = decoder_layer.self_attn
            head_dim = int(attn_mod.head_dim)
            layer_specs.append(
                (
                    decoder_layer,
                    attn_mod,
                    head_dim // 2,
                    1.0 / (head_dim**0.5),
                    attn_mod.num_heads != attn_mod.num_kv_heads,
                    int(attn_mod.q_size),
                    extract_rmsnorm_weight_eps(decoder_layer.input_layernorm),
                    _resolve_bi_linear_spec(attn_mod.qkv_proj),
                    _resolve_bi_linear_spec(attn_mod.o_proj),
                    extract_rmsnorm_weight_eps(decoder_layer.post_attention_layernorm),
                    _resolve_bi_mlp_spec(decoder_layer.mlp),
                )
            )
        final_spec = (
            extract_rmsnorm_weight_eps(lm.norm),
            _resolve_bi_linear_spec(lm_outer.lm_head),
        )
        self._ar_layer_plan_cache = (mkey, layer_specs, final_spec)
        return layer_specs, final_spec

    def forward_ar_step_batch(
        self,
        curr_tokens_list: Sequence[Any],
        pos_ids_list: Sequence[Any],
        kv_caches: Sequence[Any],
        *,
        update_past_key_values: bool = True,
        return_logits: bool = False,
    ) -> tuple[Any, list[Any]]:
        """Execute ONE `[B, D]` packed GEMM causal AR step across `B >= 1` concurrent requests."""
        import torch

        batch_size = len(kv_caches)
        if batch_size == 0:
            raise ValueError("forward_ar_step_batch requires at least 1 active request")
        if len(curr_tokens_list) != batch_size or len(pos_ids_list) != batch_size:
            raise ValueError("curr_tokens_list, pos_ids_list, and kv_caches must have identical batch length")

        self.install()
        self.ar_batched_step_calls += 1
        self.ar_batched_tokens_total += batch_size
        self.max_ar_batch_width_seen = max(self.max_ar_batch_width_seen, batch_size)
        do_update = bool(update_past_key_values)

        if not self._supports_packed_ar_gemm():
            outs, caches = [], []
            for tok_t, pos_t, cache in zip(curr_tokens_list, pos_ids_list, kv_caches):
                out = self.bagel.language_model(
                    packed_text_ids=tok_t,
                    query_lens=torch.ones_like(tok_t),
                    packed_query_position_ids=pos_t,
                    past_key_values=cache,
                    update_past_key_values=do_update,
                    is_causal=True,
                    mode="und",
                )
                logits_b = self.bagel.language_model.lm_head(out.packed_query_sequence)
                outs.append(logits_b.reshape(1, -1) if return_logits else torch.argmax(logits_b, dim=-1).reshape(1))
                caches.append(out.past_key_values)
            return torch.cat(outs, dim=0), caches

        packed_ids = curr_tokens_list[0].reshape(1) if batch_size == 1 else torch.cat([t.reshape(1) for t in curr_tokens_list], dim=0)
        packed_pos = pos_ids_list[0].reshape(1) if batch_size == 1 else torch.cat([p.reshape(1) for p in pos_ids_list], dim=0)
        lm = self.lm_model
        hidden = lm.embed_tokens(packed_ids)
        cos, sin = lm.rotary_emb(hidden, packed_pos.unsqueeze(0))
        cos, sin = cos.squeeze(0), sin.squeeze(0)

        updated_caches = list(kv_caches)
        if do_update:
            for c in updated_caches:
                if isinstance(c, VmmNaiveCache) and not c.fast_ar_active:
                    try:
                        c.set_fast_ar_mode(True, reserve_tokens=128)
                    except Exception as fast_exc:
                        if not _is_interceptor_oom(fast_exc):
                            raise
                        c.invalidate_fast_ar()

        layer_specs, (final_norm_we, lm_head_spec) = self._get_ar_layer_plan()
        first_half_d = layer_specs[0][2]
        cos_h0, sin_h0 = cos[..., :first_half_d], sin[..., :first_half_d]
        use_bi = bool(self.batch_invariant_decode and 1 <= batch_size <= MAX_BATCH_INVARIANT_M)
        for (
            layer_idx,
            (
                decoder_layer,
                attn_mod,
                half_d,
                sm_scale,
                use_gqa,
                q_size,
                in_norm_we,
                qkv_spec,
                o_spec,
                post_norm_we,
                mlp_spec,
            ),
        ) in enumerate(layer_specs):
            cos_h, sin_h = (cos_h0, sin_h0) if half_d == first_half_d else (cos[..., :half_d], sin[..., :half_d])
            in_norm = (
                _run_bi_rmsnorm_spec(decoder_layer.input_layernorm, in_norm_we, hidden)
                if use_bi
                else decoder_layer.input_layernorm(hidden)
            )
            q, k, v = self._project_und_qkv_rope(
                attn_mod,
                in_norm,
                cos_h,
                sin_h,
                num_rows=batch_size,
                use_batch_invariant=use_bi,
                qkv_spec=qkv_spec,
            )

            if batch_size == 1:
                fk, fv, _ = self._append_cache_kv(updated_caches[0], layer_idx, k, v, update_past_key_values=do_update)
                attn_packed = _sdpa_4d(q, fk, fv, scale=sm_scale, enable_gqa=use_gqa).reshape(1, q_size)
            else:
                attn_packed = torch.empty((batch_size, q_size), dtype=v.dtype, device=q.device)
                for b in range(batch_size):
                    fkb, fvb, _ = self._append_cache_kv(updated_caches[b], layer_idx, k[b : b + 1], v[b : b + 1], update_past_key_values=do_update)
                    attn_packed[b : b + 1] = _sdpa_4d(q[b : b + 1], fkb, fvb, scale=sm_scale, enable_gqa=use_gqa).reshape(1, q_size)
            self.ar_q1_fast_attn_calls += batch_size

            if use_bi:
                attn_proj = _unpack_add_bias(_run_bi_linear_spec(attn_mod.o_proj, o_spec, attn_packed, return_tuple=True))
                if o_spec is not None:
                    self.batch_invariant_gemm_calls += 1
            else:
                attn_proj = _unpack_add_bias(attn_mod.o_proj(attn_packed))
            hidden = hidden + attn_proj
            post_norm = (
                _run_bi_rmsnorm_spec(decoder_layer.post_attention_layernorm, post_norm_we, hidden)
                if use_bi
                else decoder_layer.post_attention_layernorm(hidden)
            )
            if use_bi and mlp_spec is not None:
                if mlp_spec[0] == "A":
                    _, gu_spec, act_fn, down_spec = mlp_spec
                    gu_out = _unpack_add_bias(_run_bi_linear_spec(decoder_layer.mlp.gate_up_proj, gu_spec, post_norm, return_tuple=True))
                    mlp_out = _unpack_add_bias(_run_bi_linear_spec(decoder_layer.mlp.down_proj, down_spec, act_fn(gu_out), return_tuple=True))
                else:
                    _, gate_spec, up_spec, act_fn, down_spec = mlp_spec
                    g_out = _unpack_add_bias(_run_bi_linear_spec(decoder_layer.mlp.gate_proj, gate_spec, post_norm, return_tuple=True))
                    u_out = _unpack_add_bias(_run_bi_linear_spec(decoder_layer.mlp.up_proj, up_spec, post_norm, return_tuple=True))
                    mlp_out = _unpack_add_bias(_run_bi_linear_spec(decoder_layer.mlp.down_proj, down_spec, act_fn(g_out) * u_out, return_tuple=True))
                self.batch_invariant_gemm_calls += 2
            else:
                mlp_out = decoder_layer.mlp(post_norm)
            hidden = hidden + mlp_out

        normed_h = _run_bi_rmsnorm_spec(lm.norm, final_norm_we, hidden) if use_bi else lm.norm(hidden)
        lm_h = self.bagel.language_model.lm_head
        if use_bi:
            logits = _run_bi_linear_spec(lm_h, lm_head_spec, normed_h, return_tuple=False)
            if lm_head_spec is not None:
                self.batch_invariant_gemm_calls += 1
        else:
            logits = lm_h(normed_h)
        return (logits if return_logits else torch.argmax(logits, dim=-1)), updated_caches

    def _install_und_attn_hooks(self) -> None:
        self._orig_forward_unds.clear()
        ic = self
        for layer in getattr(self.lm_model, "layers", None) or []:
            attn_mod = getattr(layer, "self_attn", None)
            orig_und = getattr(attn_mod, "_forward_und", None) if attn_mod is not None else None
            if not callable(orig_und):
                continue
            self._orig_forward_unds.append((attn_mod, orig_und))

            def _make_fast_forward_und(mod: Any):
                def _fast_forward_und(
                    packed_query_sequence: Any,
                    packed_query_position_embeddings: Any,
                    past_key_values: Any,
                    is_causal: bool,
                    update_past_key_values: bool = True,
                ) -> tuple[Any, Any]:
                    import torch

                    cos_h, sin_h = [x[..., : mod.head_dim // 2] for x in packed_query_position_embeddings]
                    q, k, v = ic._project_und_qkv_rope(mod, packed_query_sequence, cos_h, sin_h, num_rows=-1)
                    fk, fv, cache_len = ic._append_cache_kv(past_key_values, mod.layer_idx, k, v, update_past_key_values=bool(update_past_key_values))
                    q_len, sm_scale, use_gqa = int(q.shape[0]), 1.0 / (mod.head_dim**0.5), mod.num_heads != mod.num_kv_heads
                    if q_len == 1:
                        ic.ar_q1_fast_attn_calls += 1
                        attn_out = _sdpa_4d(q, fk, fv, scale=sm_scale, enable_gqa=use_gqa)
                    elif is_causal and cache_len > 0:
                        k_len = int(fk.shape[0])
                        mask = torch.arange(k_len, device=q.device).unsqueeze(0) > (cache_len + torch.arange(q_len, device=q.device).unsqueeze(1))
                        bias = torch.zeros(q_len, k_len, dtype=q.dtype, device=q.device).masked_fill_(mask, float("-inf"))
                        attn_out = _sdpa_4d(q, fk, fv, scale=sm_scale, enable_gqa=use_gqa, attn_mask=bias.unsqueeze(0).unsqueeze(0))
                    else:
                        attn = mod.attn_causal if is_causal else mod.attn_noncausal
                        attn_out = attn(q.unsqueeze(0), fk.unsqueeze(0), fv.unsqueeze(0))
                    attn_out = _unpack_add_bias(mod.o_proj(attn_out.squeeze(0).reshape(-1, mod.q_size)))
                    return attn_out, past_key_values

                return _fast_forward_und

            attn_mod._forward_und = _make_fast_forward_und(attn_mod)

    def _forward_gen_cfg_branch(
        self,
        *,
        packed_query_sequence: Any,
        query_lens: Any,
        packed_query_position_ids: Any,
        past_key_values: Any,
        update_past_key_values: bool,
        is_causal: bool,
        packed_vae_token_indexes: Any,
        packed_text_indexes: Any,
        packed_text_ids: Any,
        call_kw: dict[str, Any],
    ) -> Any:
        """Unbatched per-CFG-branch & Attn/MLP sub-layer preemption path (active only inside `cfg_branch_preempt_scope`)."""
        import torch

        granularity = self._cfg_branch_granularity
        on_quantum = self._cfg_branch_on_quantum
        on_step = self._cfg_branch_on_step
        record_events = self._cfg_branch_record_events
        cur_step = self._cfg_branch_step_idx
        self._cfg_branch_step_idx = cur_step + 1

        if granularity == "step":
            out = self._orig_lm_forward(**call_kw)
            if on_step is not None:
                on_step(cur_step)
            return out

        lm = self.lm_model
        if packed_query_sequence is None:
            packed_query_sequence = lm.embed_tokens(packed_text_ids)

        pos_emb = None
        if hasattr(lm, "rotary_emb") and packed_query_position_ids is not None:
            cos, sin = lm.rotary_emb(packed_query_sequence, packed_query_position_ids.unsqueeze(0))
            pos_emb = (cos.squeeze(0), sin.squeeze(0))

        use_moe = bool(getattr(lm, "use_moe", False))
        layers = lm.layers
        num_layers = len(layers)

        if granularity == "grouped_layer":
            extra = (
                {
                    "mode": "gen",
                    "packed_vae_token_indexes": packed_vae_token_indexes,
                    "packed_text_indexes": packed_text_indexes,
                }
                if use_moe
                else {}
            )
            nb = int(len(query_lens)) if (query_lens is not None and hasattr(query_lens, "__len__")) else 1
            for lidx, decoder_layer in enumerate(layers):
                self._wait_pager_layer(lidx, force_even_with_hooks=False)
                ev_pair = None
                if record_events:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    ev_pair = (ev0, ev1)
                packed_query_sequence, past_key_values = decoder_layer(
                    hidden_states=packed_query_sequence,
                    encoder_hidden_states=None,
                    query_lens=query_lens,
                    packed_query_position_embeddings=pos_emb,
                    past_key_values=past_key_values,
                    update_past_key_values=update_past_key_values,
                    is_causal=is_causal,
                    **extra,
                )
                if ev_pair is not None:
                    ev_pair[1].record()
                is_end = lidx == (num_layers - 1)
                if on_quantum is not None:
                    on_quantum(
                        QuantumBoundaryInfo(
                            step_idx=cur_step,
                            layer_idx=lidx,
                            num_layers=num_layers,
                            branch_idx=0,
                            num_branches=nb,
                            branch_name="grouped_all",
                            sub_block="grouped_layer",
                            next_sub_block="step_end" if is_end else "grouped_layer",
                            is_step_end=is_end,
                            cuda_events=ev_pair,
                        )
                    )
            if hasattr(lm, "norm"):
                if use_moe:
                    packed_query_sequence = lm.norm(packed_query_sequence, packed_text_indexes, packed_vae_token_indexes)
                else:
                    packed_query_sequence = lm.norm(packed_query_sequence)
            if on_step is not None:
                on_step(cur_step)
            return _make_navit_output(packed_query_sequence, past_key_values)

        ql_list = (
            [int(x) for x in query_lens.tolist()]
            if (query_lens is not None and hasattr(query_lens, "tolist"))
            else [int(packed_query_sequence.shape[0])]
        )
        num_branches = max(1, len(ql_list))
        offsets = [0]
        for ln in ql_list:
            offsets.append(offsets[-1] + int(ln))

        branch_hidden: list[Any] = [
            packed_query_sequence[offsets[b] : offsets[b + 1]] for b in range(num_branches)
        ]
        branch_qlens: list[Any] = [
            query_lens[b : b + 1] if (query_lens is not None and hasattr(query_lens, "__getitem__")) else query_lens
            for b in range(num_branches)
        ]
        if pos_emb is not None:
            cos_all, sin_all = pos_emb
            branch_pos_embs: list[Any] = [
                (cos_all[offsets[b] : offsets[b + 1]], sin_all[offsets[b] : offsets[b + 1]])
                for b in range(num_branches)
            ]
        else:
            branch_pos_embs = [None] * num_branches

        if use_moe and packed_text_indexes is not None and packed_vae_token_indexes is not None:
            equal_lens = all(ln == ql_list[0] for ln in ql_list)
            if (
                equal_lens
                and (int(packed_text_indexes.shape[0]) % num_branches == 0)
                and (int(packed_vae_token_indexes.shape[0]) % num_branches == 0)
            ):
                t_per = int(packed_text_indexes.shape[0]) // num_branches
                v_per = int(packed_vae_token_indexes.shape[0]) // num_branches
                branch_text_idxs = [
                    packed_text_indexes[b * t_per : (b + 1) * t_per] - offsets[b]
                    for b in range(num_branches)
                ]
                branch_vae_idxs = [
                    packed_vae_token_indexes[b * v_per : (b + 1) * v_per] - offsets[b]
                    for b in range(num_branches)
                ]
            else:
                branch_text_idxs = []
                branch_vae_idxs = []
                for b in range(num_branches):
                    lo, hi = offsets[b], offsets[b + 1]
                    t_mask = (packed_text_indexes >= lo) & (packed_text_indexes < hi)
                    v_mask = (packed_vae_token_indexes >= lo) & (packed_vae_token_indexes < hi)
                    branch_text_idxs.append(packed_text_indexes[t_mask] - lo)
                    branch_vae_idxs.append(packed_vae_token_indexes[v_mask] - lo)
        else:
            branch_text_idxs = [None] * num_branches
            branch_vae_idxs = [None] * num_branches

        branch_pkvs = split_merged_naive_cache(
            past_key_values, num_branches=num_branches, num_layers=num_layers
        )
        split_sublayer = bool(granularity == "cfg_branch_sublayer" and use_moe)

        for lidx, decoder_layer in enumerate(layers):
            self._wait_pager_layer(lidx, force_even_with_hooks=split_sublayer)
            for bidx in range(num_branches):
                is_last_pair = (lidx == (num_layers - 1)) and (bidx == (num_branches - 1))
                bname = _branch_label(bidx)

                if not split_sublayer:
                    extra_b = (
                        {
                            "mode": "gen",
                            "packed_vae_token_indexes": branch_vae_idxs[bidx],
                            "packed_text_indexes": branch_text_idxs[bidx],
                        }
                        if use_moe
                        else {}
                    )
                    ev_pair = None
                    if record_events:
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        ev_pair = (ev0, ev1)
                    h_out, pkv_out = decoder_layer(
                        hidden_states=branch_hidden[bidx],
                        encoder_hidden_states=None,
                        query_lens=branch_qlens[bidx],
                        packed_query_position_embeddings=branch_pos_embs[bidx],
                        past_key_values=branch_pkvs[bidx],
                        update_past_key_values=update_past_key_values,
                        is_causal=is_causal,
                        **extra_b,
                    )
                    if ev_pair is not None:
                        ev_pair[1].record()
                    branch_hidden[bidx] = h_out
                    branch_pkvs[bidx] = pkv_out
                    if on_quantum is not None:
                        on_quantum(
                            QuantumBoundaryInfo(
                                step_idx=cur_step,
                                layer_idx=lidx,
                                num_layers=num_layers,
                                branch_idx=bidx,
                                num_branches=num_branches,
                                branch_name=bname,
                                sub_block="branch_layer",
                                next_sub_block="step_end" if is_last_pair else "branch_layer",
                                is_step_end=is_last_pair,
                                cuda_events=ev_pair,
                            )
                        )
                else:
                    ev_attn = None
                    if record_events:
                        ea0 = torch.cuda.Event(enable_timing=True)
                        ea1 = torch.cuda.Event(enable_timing=True)
                        ea0.record()
                        ev_attn = (ea0, ea1)
                    h_mid, pkv_out = _run_moe_gen_attn_block(
                        decoder_layer,
                        branch_hidden[bidx],
                        query_lens=branch_qlens[bidx],
                        pos_emb=branch_pos_embs[bidx],
                        past_key_values=branch_pkvs[bidx],
                        update_past_key_values=update_past_key_values,
                        is_causal=is_causal,
                        text_indices=branch_text_idxs[bidx],
                        vae_indices=branch_vae_idxs[bidx],
                    )
                    if ev_attn is not None:
                        ev_attn[1].record()
                    branch_hidden[bidx] = h_mid
                    branch_pkvs[bidx] = pkv_out
                    if on_quantum is not None:
                        on_quantum(
                            QuantumBoundaryInfo(
                                step_idx=cur_step,
                                layer_idx=lidx,
                                num_layers=num_layers,
                                branch_idx=bidx,
                                num_branches=num_branches,
                                branch_name=bname,
                                sub_block="attn",
                                next_sub_block="mlp",
                                is_step_end=False,
                                cuda_events=ev_attn,
                            )
                        )

                    ev_mlp = None
                    if record_events:
                        em0 = torch.cuda.Event(enable_timing=True)
                        em1 = torch.cuda.Event(enable_timing=True)
                        em0.record()
                        ev_mlp = (em0, em1)
                    h_out = _run_moe_gen_mlp_block(
                        decoder_layer,
                        branch_hidden[bidx],
                        text_indices=branch_text_idxs[bidx],
                        vae_indices=branch_vae_idxs[bidx],
                    )
                    if ev_mlp is not None:
                        ev_mlp[1].record()
                    branch_hidden[bidx] = h_out
                    if on_quantum is not None:
                        on_quantum(
                            QuantumBoundaryInfo(
                                step_idx=cur_step,
                                layer_idx=lidx,
                                num_layers=num_layers,
                                branch_idx=bidx,
                                num_branches=num_branches,
                                branch_name=bname,
                                sub_block="mlp",
                                next_sub_block="step_end" if is_last_pair else "attn",
                                is_step_end=is_last_pair,
                                cuda_events=ev_mlp,
                            )
                        )

        packed_out = branch_hidden[0] if num_branches == 1 else torch.cat(branch_hidden, dim=0)
        if hasattr(lm, "norm"):
            if use_moe:
                packed_out = lm.norm(packed_out, packed_text_indexes, packed_vae_token_indexes)
            else:
                packed_out = lm.norm(packed_out)
        if on_step is not None:
            on_step(cur_step)
        return _make_navit_output(packed_out, past_key_values)

    @contextmanager
    def cfg_branch_preempt_scope(
        self,
        on_quantum_complete: Callable[[QuantumBoundaryInfo], None] | None = None,
        *,
        granularity: str = "cfg_branch",
        record_quantum_events: bool = False,
        on_step_complete: Callable[[int], None] | None = None,
    ):
        """Temporarily enable per-CFG-branch / sub-layer preemption on `mode == 'gen'`."""
        if granularity not in ("step", "grouped_layer", "cfg_branch", "cfg_branch_sublayer"):
            raise ValueError(f"unsupported granularity: {granularity!r}")
        self.install()
        prev = (
            self._cfg_branch_granularity,
            self._cfg_branch_on_quantum,
            self._cfg_branch_on_step,
            self._cfg_branch_record_events,
            self._cfg_branch_step_idx,
        )
        self._cfg_branch_granularity = granularity
        self._cfg_branch_on_quantum = on_quantum_complete
        self._cfg_branch_on_step = on_step_complete
        self._cfg_branch_record_events = bool(record_quantum_events)
        self._cfg_branch_step_idx = 0
        try:
            yield self
        finally:
            (
                self._cfg_branch_granularity,
                self._cfg_branch_on_quantum,
                self._cfg_branch_on_step,
                self._cfg_branch_record_events,
                self._cfg_branch_step_idx,
            ) = prev

    def install(self) -> None:
        if self._installed:
            return
        ic = self
        self._orig_lm_forward, self._orig_bagel_forward = self.lm_model.forward, self.bagel.forward
        self._install_und_attn_hooks()

        def _intercepted_lm_forward(
            packed_query_sequence=None,
            query_lens=None,
            packed_query_position_ids=None,
            past_key_values=None,
            update_past_key_values=True,
            is_causal=True,
            mode="und",
            packed_vae_token_indexes=None,
            packed_text_indexes=None,
            packed_text_ids=None,
            return_embeddings_only=False,
        ):
            call_kw = dict(
                packed_query_sequence=packed_query_sequence,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                past_key_values=past_key_values,
                update_past_key_values=update_past_key_values,
                is_causal=is_causal,
                mode=mode,
                packed_vae_token_indexes=packed_vae_token_indexes,
                packed_text_indexes=packed_text_indexes,
                packed_text_ids=packed_text_ids,
                return_embeddings_only=return_embeddings_only,
            )
            sched = ic._active_scheduler
            if mode != "gen" or return_embeddings_only or (sched is not None and sched.in_ar_yield):
                return ic._orig_lm_forward(**call_kw)
            # Single fast-path check (0.000 ms extra per-layer overhead on production eager path).
            if ic._cfg_branch_granularity is not None:
                if update_past_key_values:
                    return ic._orig_lm_forward(**call_kw)
                ic._gen_depth += 1
                try:
                    return ic._forward_gen_cfg_branch(
                        packed_query_sequence=packed_query_sequence,
                        query_lens=query_lens,
                        packed_query_position_ids=packed_query_position_ids,
                        past_key_values=past_key_values,
                        update_past_key_values=update_past_key_values,
                        is_causal=is_causal,
                        packed_vae_token_indexes=packed_vae_token_indexes,
                        packed_text_indexes=packed_text_indexes,
                        packed_text_ids=packed_text_ids,
                        call_kw=call_kw,
                    )
                finally:
                    ic._gen_depth -= 1
            ic._gen_depth += 1
            try:
                if sched is None or sched.mode != "layer_chunk":
                    return ic._orig_lm_forward(**call_kw)
                lm = ic.lm_model
                if packed_query_sequence is None:
                    packed_query_sequence = lm.embed_tokens(packed_text_ids)
                pos_emb = None
                if hasattr(lm, "rotary_emb") and packed_query_position_ids is not None:
                    cos, sin = lm.rotary_emb(packed_query_sequence, packed_query_position_ids.unsqueeze(0))
                    pos_emb = (cos.squeeze(0), sin.squeeze(0))
                # Hoist step-level invariants once per DiT step (zero per-layer hasattr/allocs).
                layers = lm.layers
                num_layers = len(layers)
                use_moe = bool(getattr(lm, "use_moe", False))
                extra = (
                    {
                        "mode": "gen",
                        "packed_vae_token_indexes": packed_vae_token_indexes,
                        "packed_text_indexes": packed_text_indexes,
                    }
                    if use_moe
                    else {}
                )
                num_b = (
                    int(len(query_lens))
                    if (query_lens is not None and hasattr(query_lens, "__len__") and len(query_lens) > 0)
                    else 1
                )
                use_moe_gen = use_moe and packed_text_indexes is not None and packed_vae_token_indexes is not None
                seq_tokens = (
                    int(packed_query_sequence.shape[0])
                    if (
                        packed_query_sequence is not None
                        and hasattr(packed_query_sequence, "shape")
                        and len(packed_query_sequence.shape) >= 2
                    )
                    else 0
                )
                first_layer = layers[0] if num_layers > 0 else None
                sublayer_capable = (
                    use_moe_gen
                    and seq_tokens >= 6144
                    and first_layer is not None
                    and hasattr(first_layer, "input_layernorm")
                    and hasattr(first_layer, "self_attn")
                    and hasattr(first_layer, "post_attention_layernorm")
                    and hasattr(first_layer, "mlp")
                    and hasattr(first_layer, "mlp_moe_gen")
                )
                sched_should_split = (
                    sched.should_split_sublayer
                    if (sublayer_capable and callable(getattr(sched, "should_split_sublayer", None)))
                    else None
                )
                on_layer_complete = sched.on_gen_layer_complete
                on_sublayer_complete = sched.on_gen_sublayer_complete if sched_should_split is not None else None
                pager = ic.pager
                pager_wait = pager.wait_layer_if_needed if pager is not None else None
                pager_hooks = bool(pager.spec.install_module_hooks) if pager is not None else False
                pager_sub_tag = "forward" if pager_hooks else "interceptor_gen"
                perf_counter = time.perf_counter

                for layer_idx, decoder_layer in enumerate(layers):
                    if sched_should_split is not None and sched_should_split(num_branches=num_b):
                        if pager_wait is not None:
                            pager_wait(layer_idx, pager_sub_tag)
                        ic.sublayer_split_layers += 1
                        t_a0 = perf_counter()
                        packed_query_sequence, past_key_values = _run_moe_gen_attn_block(
                            decoder_layer,
                            packed_query_sequence,
                            query_lens=query_lens,
                            pos_emb=pos_emb,
                            past_key_values=past_key_values,
                            update_past_key_values=update_past_key_values,
                            is_causal=is_causal,
                            text_indices=packed_text_indexes,
                            vae_indices=packed_vae_token_indexes,
                        )
                        on_sublayer_complete(
                            layer_idx=layer_idx,
                            num_layers=num_layers,
                            t_sub_start_s=t_a0,
                            sub_fraction=0.35,
                            next_fraction=0.65,
                            num_branches=num_b,
                        )
                        t_m0 = perf_counter()
                        packed_query_sequence = _run_moe_gen_mlp_block(
                            decoder_layer,
                            packed_query_sequence,
                            text_indices=packed_text_indexes,
                            vae_indices=packed_vae_token_indexes,
                        )
                        on_sublayer_complete(
                            layer_idx=layer_idx,
                            num_layers=num_layers,
                            t_sub_start_s=t_m0,
                            sub_fraction=0.65,
                            next_fraction=(0.35 if (layer_idx + 1 < num_layers) else 1.0),
                            num_branches=num_b,
                        )
                        continue
                    if pager_wait is not None and not pager_hooks:
                        pager_wait(layer_idx, "interceptor_gen")
                    t_l0 = perf_counter()
                    packed_query_sequence, past_key_values = decoder_layer(
                        hidden_states=packed_query_sequence,
                        encoder_hidden_states=None,
                        query_lens=query_lens,
                        packed_query_position_embeddings=pos_emb,
                        past_key_values=past_key_values,
                        update_past_key_values=update_past_key_values,
                        is_causal=is_causal,
                        **extra,
                    )
                    on_layer_complete(
                        layer_idx=layer_idx,
                        num_layers=num_layers,
                        t_layer_start_s=t_l0,
                        num_branches=num_b,
                    )
                if hasattr(lm, "norm"):
                    if use_moe:
                        packed_query_sequence = lm.norm(
                            packed_query_sequence, packed_text_indexes, packed_vae_token_indexes
                        )
                    else:
                        packed_query_sequence = lm.norm(packed_query_sequence)
                return _make_navit_output(packed_query_sequence, past_key_values)
            finally:
                ic._gen_depth -= 1

        def _intercepted_bagel_forward(*args: Any, **kwargs: Any) -> Any:
            sched, t_s0 = ic._active_scheduler, time.perf_counter()
            ar_before_ms = float(sched.ar_compute_total_ms) if sched is not None else 0.0
            if sched is not None and callable(getattr(sched, "on_dit_step_start", None)):
                sched.on_dit_step_start()
            ic._gen_depth += 1
            try:
                out = ic._orig_bagel_forward(*args, **kwargs)
            finally:
                ic._gen_depth -= 1
            if ic._step0_release_cb is not None and not ic._step0_done:
                cb = ic._step0_release_cb
                ic._step0_done, ic._step0_release_cb = True, None
                cb()
            if sched is not None:
                sched.on_dit_step_complete(step_start_s=t_s0, ar_compute_before_ms=ar_before_ms)
            return out

        self.lm_model.forward = _intercepted_lm_forward
        self.bagel.forward = _intercepted_bagel_forward
        try:
            setattr(self.lm_model, "_morphserve_interceptor", self)
        except Exception:
            pass
        self._installed = True

    def uninstall(self) -> None:
        self._cfg_active = self._cfg_enabled = self._cfg_hooks_installed = False
        self._cfg_branch_granularity = None
        self._cfg_branch_on_quantum = None
        self._cfg_branch_on_step = None
        for attn_mod, orig_gen in self._orig_forward_gens:
            attn_mod._forward_gen = orig_gen
        self._orig_forward_gens.clear()
        self.clear_workspace_caches()
        for attn_mod, orig_und in self._orig_forward_unds:
            attn_mod._forward_und = orig_und
        self._orig_forward_unds.clear()
        if not self._installed:
            return
        if self._orig_lm_forward is not None:
            self.lm_model.forward, self._orig_lm_forward = self._orig_lm_forward, None
        if self._orig_bagel_forward is not None:
            self.bagel.forward, self._orig_bagel_forward = self._orig_bagel_forward, None
        if getattr(self.lm_model, "_morphserve_interceptor", None) is self:
            try:
                delattr(self.lm_model, "_morphserve_interceptor")
            except Exception:
                pass
        self._installed = False

    @contextmanager
    def generation_session(
        self,
        *,
        pager: Any | None = None,
        use_cfg_patch: bool = True,
        scheduler: Any | None = None,
        pacer: Any | None = None,
        rank: int = 0,
        prefetch_all: bool = True,
        reset_cfg_stats: bool = True,
        exclude_session_ids: Sequence[int] = (),
    ):
        """Coordinate Pager + Pacer + SharedPrefix-CFG + EDF Scheduler over DiT denoising steps."""
        self.install()
        eff_pager = pager if pager is not None else self.pager
        if eff_pager is not None:
            self.bind_pager(eff_pager)
        prev = (self._active_scheduler, self._step0_release_cb, self._step0_done)
        with ExitStack() as stack:
            if eff_pager is not None:
                stack.enter_context(eff_pager.generation_mode(prefetch_all=prefetch_all, pacer=pacer, rank=rank, exclude_session_ids=exclude_session_ids))
                if pacer is not None and callable(getattr(eff_pager, "release_active_pacer", None)):
                    self._step0_release_cb, self._step0_done = (lambda: eff_pager.release_active_pacer(sync_stream=True)), False
            if use_cfg_patch and self._cfg_enabled:
                stack.enter_context(self.shared_prefix_cfg_scope(reset_stats=reset_cfg_stats))
            if scheduler is not None:
                scheduler.begin_session_clock()
                self._active_scheduler = scheduler
            try:
                yield self
            finally:
                self._active_scheduler, self._step0_release_cb, self._step0_done = prev
                SharedPrefixCache.clear_memo()
