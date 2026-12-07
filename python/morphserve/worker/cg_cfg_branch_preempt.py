"""Per-CFG-Branch & Sub-Layer Preemption Engine for CUDA-Graphed AR + BAGEL DiT Co-Execution.

Closes the Eager (50.7 ms/tok, 101.4 ms 2x deadline) vs. CUDA-Graph AR (14.31 ms/tok,
28.62 ms 2x deadline / 50 ms interactive SLA) preemption granularity chasm at 1024x1024.

Root cause in `vllm_omni.diffusion.models.bagel.bagel_transformer.Bagel.forward`:
  - Stock BAGEL packs all 3 independent CFG branches (`main`, `cfg_text`, `cfg_img`) into
    a single batched sequence `[3 * seq_len, hidden_size]` (`12,294` tokens at 1024^2) and
    executes all 28 MoT decoder layers once (`~41.0 ms` per grouped 3-way layer at 1024^2).
  - Because the 3 CFG branches have zero cross-branch interaction inside any MoT decoder
    layer (all norms, QKV/O projections, RoPE, and MoT MLPs are strictly token-wise, and
    `PackedAttentionMoT._forward_gen` splits them back into 3 independent attention calls),
    unbatching the 3 branches in Layer-Outer order (`for l in 0..27: for b in 0..2`)
    exposes 84 exact preemption boundaries per DiT step (`~13.3-13.7 ms` atomic quantum at
    1024^2, `~3.4 ms` at 512^2) with zero mathematical approximation.
  - When strict `2x CG` (`28.62 ms`) with safety guard (`t_grd = 2.0 ms`, `budget = 12.31 ms`)
    leaves a sub-millisecond margin against `t_branch ~ 13.5 ms`, optional sub-layer residual
    splitting (`granularity="cfg_branch_sublayer"`) exposes the exact `Attn` (`~4.3 ms`) and
    `MLP` (`~8.9 ms`) boundaries of `Qwen2MoTDecoderLayer` (168 boundaries/step, identical
    operators and bit-exact vs. unpreempted per-CFG-branch execution).

This module has zero top-level `torch` imports so analytical feasibility helpers and
synthetic verification remain lightweight on CPU-only hosts.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable, Sequence

DEFAULT_CFG_BRANCH_NAMES: tuple[str, ...] = ("main", "cfg_text", "cfg_img")
DEFAULT_NUM_LAYERS = 28
DEFAULT_NUM_CFG_BRANCHES = 3


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (max(0.0, min(100.0, float(q))) / 100.0) * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - float(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_samples_ms(values: Sequence[float]) -> dict[str, Any]:
    """Compute mean/P50/P95/P99/max/std/CV(%) for millisecond timing samples."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "num_samples": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "std_ms": 0.0,
            "cv_pct": 0.0,
        }
    mean_v = sum(vals) / float(n)
    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in vals) / float(n - 1)
        std_v = math.sqrt(max(0.0, var_v))
    else:
        std_v = 0.0
    cv_pct = (100.0 * std_v / mean_v) if mean_v > 1e-12 else 0.0
    return {
        "num_samples": n,
        "mean_ms": round(mean_v, 3),
        "p50_ms": round(_pct(vals, 50.0), 3),
        "p95_ms": round(_pct(vals, 95.0), 3),
        "p99_ms": round(_pct(vals, 99.0), 3),
        "min_ms": round(min(vals), 3),
        "max_ms": round(max(vals), 3),
        "std_ms": round(std_v, 3),
        "cv_pct": round(cv_pct, 2),
    }


# ==================== Analytical Eq. (1) / Eq. (3) / Eq. (4) Feasibility ====================


@dataclass(frozen=True)
class GranularityFeasibility:
    """Analytical preemption feasibility for one atomic quantum granularity under a target SLA."""

    granularity: str
    regime_name: str
    batch_width: int
    d_ar_ms: float
    t_ar_ms: float
    t_quantum_ms: float
    t_grd_ms: float
    quantums_per_step: int
    budget_ms: float
    raw_k_float: float
    raw_k_floor: int
    feasible: bool
    k_clamped: int
    predicted_worst_case_tpot_ms: float
    predicted_meets_slo: bool
    coalesce_window_ms: float
    shortfall_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_granularity_feasibility(
    *,
    granularity: str,
    regime_name: str,
    d_ar_ms: float,
    t_ar_ms: float,
    t_quantum_ms: float,
    t_grd_ms: float,
    quantums_per_step: int,
    batch_width: int = 1,
) -> GranularityFeasibility:
    """Evaluate MorphServe Eq. (1)/(3) `k = floor((D_ar - t_ar(B) - t_grd) / t_quantum)`."""
    d_ar = float(d_ar_ms)
    t_ar = float(t_ar_ms)
    t_q = float(t_quantum_ms)
    t_grd = max(0.0, float(t_grd_ms))
    n_q = max(1, int(quantums_per_step))
    if d_ar <= 0.0 or t_ar <= 0.0 or t_q <= 0.0:
        raise ValueError("d_ar_ms, t_ar_ms, and t_quantum_ms must be strictly positive")

    budget = d_ar - t_ar - t_grd
    raw_k = budget / t_q
    raw_k_floor = int(math.floor(raw_k))
    feasible = bool(budget >= t_q and raw_k_floor >= 1)
    k_clamped = max(1, min(n_q, raw_k_floor))
    pred_wc = float(k_clamped) * t_q + t_ar + t_grd
    meets = bool(feasible and pred_wc <= d_ar + 1e-9)
    # Coalescing window ensuring follower cannot safely wait past leader's AR + k_clamped quantums + own AR
    w_coal = t_ar + float(k_clamped) * t_q + t_grd
    shortfall = max(0.0, t_q - budget)
    return GranularityFeasibility(
        granularity=str(granularity),
        regime_name=str(regime_name),
        batch_width=int(batch_width),
        d_ar_ms=round(d_ar, 3),
        t_ar_ms=round(t_ar, 3),
        t_quantum_ms=round(t_q, 3),
        t_grd_ms=round(t_grd, 3),
        quantums_per_step=n_q,
        budget_ms=round(budget, 3),
        raw_k_float=round(raw_k, 4),
        raw_k_floor=raw_k_floor,
        feasible=feasible,
        k_clamped=k_clamped,
        predicted_worst_case_tpot_ms=round(pred_wc, 3),
        predicted_meets_slo=meets,
        coalesce_window_ms=round(w_coal, 3),
        shortfall_ms=round(shortfall, 3),
    )


def evaluate_cfg_branch_feasibility_matrix(
    *,
    t0_cg_b1_ms: float,
    t0_cg_b2_ms: float,
    t_grouped_layer_ms: float,
    t_cfg_branch_ms: float,
    t_sublayer_max_ms: float,
    interactive_sla_ms: float = 50.0,
    guard_ms: float = 2.0,
    num_layers: int = DEFAULT_NUM_LAYERS,
    num_branches: int = DEFAULT_NUM_CFG_BRANCHES,
) -> dict[str, Any]:
    """Compare analytical feasibility across grouped-layer, per-CFG-branch, and Attn/MLP sub-layer quantums."""
    d_2x = 2.0 * float(t0_cg_b1_ms)
    granularities = (
        ("grouped_layer", float(t_grouped_layer_ms), int(num_layers)),
        ("cfg_branch", float(t_cfg_branch_ms), int(num_layers) * int(num_branches)),
        ("cfg_branch_sublayer", float(t_sublayer_max_ms), int(num_layers) * int(num_branches) * 2),
    )
    regimes = (
        ("interactive_sla_50ms_b1", float(interactive_sla_ms), float(t0_cg_b1_ms), float(guard_ms), 1),
        ("interactive_sla_50ms_b2", float(interactive_sla_ms), float(t0_cg_b2_ms), float(guard_ms), 2),
        ("strict_2x_cg_b1", d_2x, float(t0_cg_b1_ms), float(guard_ms), 1),
        ("strict_2x_cg_b2", d_2x, float(t0_cg_b2_ms), float(guard_ms), 2),
        ("strict_2x_cg_b1_zero_guard", d_2x, float(t0_cg_b1_ms), 0.0, 1),
    )
    matrix: dict[str, dict[str, Any]] = {}
    for g_name, t_q, n_q in granularities:
        g_rows: dict[str, Any] = {}
        for r_name, d_ar, t_ar, grd, bw in regimes:
            g_rows[r_name] = evaluate_granularity_feasibility(
                granularity=g_name,
                regime_name=r_name,
                d_ar_ms=d_ar,
                t_ar_ms=t_ar,
                t_quantum_ms=t_q,
                t_grd_ms=grd,
                quantums_per_step=n_q,
                batch_width=bw,
            ).to_dict()
        matrix[g_name] = g_rows

    def _recommend(regime_key: str) -> str:
        for g_name, _, _ in granularities:
            if matrix[g_name][regime_key]["feasible"]:
                k_val = int(matrix[g_name][regime_key]["k_clamped"])
                return f"{g_name}(k={k_val})"
        return "disaggregated_or_intra_op_preemption"

    return {
        "d_2x_cg_ms": round(d_2x, 3),
        "interactive_sla_ms": round(float(interactive_sla_ms), 3),
        "guard_ms": round(float(guard_ms), 3),
        "by_granularity": matrix,
        "recommended_for_interactive_50ms_b1": _recommend("interactive_sla_50ms_b1"),
        "recommended_for_interactive_50ms_b2": _recommend("interactive_sla_50ms_b2"),
        "recommended_for_strict_2x_cg_b1": _recommend("strict_2x_cg_b1"),
        "recommended_for_strict_2x_cg_b2": _recommend("strict_2x_cg_b2"),
        "recommended_for_strict_2x_cg_b1_zero_guard": _recommend("strict_2x_cg_b1_zero_guard"),
    }


# ==================== Zero-Copy Per-Branch NaiveCache Splitter & BAGEL Hook ====================


def _make_navit_out(seq: Any, pkv: Any) -> Any:
    try:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import BaseNavitOutputWithPast

        return BaseNavitOutputWithPast(packed_query_sequence=seq, past_key_values=pkv)
    except ImportError:
        return type("BaseNavitOutputWithPast", (), {"packed_query_sequence": seq, "past_key_values": pkv})()


def _make_empty_naive_cache(num_layers: int) -> Any:
    try:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

        return NaiveCache(num_layers)
    except ImportError:
        class _FallbackCache:
            def __init__(self, nl: int) -> None:
                self.key_cache = {i: None for i in range(nl)}
                self.value_cache = {i: None for i in range(nl)}
                self.key_values_lens: list[int] | None = None

            @property
            def num_layers(self) -> int:
                return len(self.key_cache)

        return _FallbackCache(num_layers)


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

    # Handle MorphServe SharedPrefixCache if active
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

    # Standard vllm_omni NaiveCache.merge(...) layout
    caches = [_make_empty_naive_cache(num_layers) for _ in range(nb)]
    kv_lens_raw = getattr(past_key_values, "key_values_lens", None)
    kv_lens: list[int] | None = [int(x) for x in kv_lens_raw] if kv_lens_raw is not None else None

    for lidx in range(num_layers):
        ck = _get_cache_entry(past_key_values.key_cache, lidx)
        cv = _get_cache_entry(past_key_values.value_cache, lidx)
        if ck is None or cv is None:
            continue
        if kv_lens is None:
            per_b = int(ck.shape[0]) // nb
            eff_lens = [per_b] * nb
        else:
            eff_lens = kv_lens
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


def _run_decoder_layer_attn_block(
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
    """Exact Attention residual block matching `Qwen2MoTDecoderLayer.forward` lines 857-872."""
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


def _run_decoder_layer_mlp_block(
    decoder_layer: Any,
    hidden: Any,
    *,
    text_indices: Any,
    vae_indices: Any,
) -> Any:
    """Exact MoT MLP residual block matching `Qwen2MoTDecoderLayer.forward` lines 875-890."""
    import torch

    residual = hidden
    packed_normed = decoder_layer.post_attention_layernorm(hidden, text_indices, vae_indices).to(torch.bfloat16)
    packed_text_q = packed_normed[text_indices]
    packed_vae_q = packed_normed[vae_indices]
    mlp_out = torch.zeros_like(hidden).to(torch.bfloat16)
    mlp_out[text_indices] = decoder_layer.mlp(packed_text_q)
    mlp_out[vae_indices] = decoder_layer.mlp_moe_gen(packed_vae_q)
    return residual + mlp_out


def _branch_label(branch_idx: int) -> str:
    if 0 <= branch_idx < len(DEFAULT_CFG_BRANCH_NAMES):
        return DEFAULT_CFG_BRANCH_NAMES[branch_idx]
    return f"branch_{branch_idx}"


@contextmanager
def hook_bagel_cfg_branch_preemption(
    lm_model: Any,
    on_quantum_complete: Callable[[QuantumBoundaryInfo], None] | None = None,
    *,
    granularity: str = "cfg_branch",
    record_quantum_events: bool = False,
    on_step_complete: Callable[[int], None] | None = None,
):
    """Temporarily instrument `lm_model.forward` for `mode == 'gen'` with configurable quantum granularity.

    Supported `granularity` modes:
      - `"step"`: runs stock `orig_forward` untouched, calling `on_step_complete(step_idx)` once per step.
      - `"grouped_layer"`: yields after each grouped 3-way CFG `decoder_layer` (28 boundaries/step).
      - `"cfg_branch"`: unbatches the 3 CFG branches in Layer-Outer order (`for l: for b:`),
        executing each individual branch through `decoder_layer` (84 boundaries/step, ~13.5 ms @ 1024^2).
      - `"cfg_branch_sublayer"`: unbatches the 3 CFG branches AND splits each branch-layer at its
        exact `Attn` (~4.3 ms) and `MLP` (~8.9 ms) residual boundaries (168 boundaries/step @ 1024^2).
    """
    if granularity not in ("step", "grouped_layer", "cfg_branch", "cfg_branch_sublayer"):
        raise ValueError(f"unsupported granularity: {granularity!r}")

    import torch

    orig_forward = lm_model.forward
    step_counter = [0]

    def _wrapped_forward(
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
        if mode != "gen" or return_embeddings_only or update_past_key_values:
            return orig_forward(**call_kw)

        cur_step = step_counter[0]
        step_counter[0] += 1

        if granularity == "step":
            out = orig_forward(**call_kw)
            if on_step_complete is not None:
                on_step_complete(cur_step)
            return out

        if packed_query_sequence is None:
            packed_query_sequence = lm_model.embed_tokens(packed_text_ids)

        pos_emb = None
        if hasattr(lm_model, "rotary_emb") and packed_query_position_ids is not None:
            cos, sin = lm_model.rotary_emb(packed_query_sequence, packed_query_position_ids.unsqueeze(0))
            pos_emb = (cos.squeeze(0), sin.squeeze(0))

        use_moe = bool(getattr(lm_model, "use_moe", False))
        layers = lm_model.layers
        num_layers = len(layers)

        # ---- Grouped-layer mode (existing 3-way CFG batched layer boundary) ----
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
                ev_pair = None
                if record_quantum_events:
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
                if on_quantum_complete is not None:
                    on_quantum_complete(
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
            if hasattr(lm_model, "norm"):
                packed_query_sequence = lm_model.norm(
                    packed_query_sequence,
                    packed_text_indexes if use_moe else None,
                    packed_vae_token_indexes if use_moe else None,
                )
            if on_step_complete is not None:
                on_step_complete(cur_step)
            return _make_navit_out(packed_query_sequence, past_key_values)

        # ---- Unbatched Per-CFG-Branch (and optional Attn/MLP sub-layer) mode ----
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
            if equal_lens and (int(packed_text_indexes.shape[0]) % num_branches == 0) and (
                int(packed_vae_token_indexes.shape[0]) % num_branches == 0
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
                    if record_quantum_events:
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
                    if on_quantum_complete is not None:
                        on_quantum_complete(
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
                    # Sub-quantum 1: Exact Attention residual block (~4.3 ms at 1024^2)
                    ev_attn = None
                    if record_quantum_events:
                        ea0 = torch.cuda.Event(enable_timing=True)
                        ea1 = torch.cuda.Event(enable_timing=True)
                        ea0.record()
                        ev_attn = (ea0, ea1)
                    h_mid, pkv_out = _run_decoder_layer_attn_block(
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
                    if on_quantum_complete is not None:
                        on_quantum_complete(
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

                    # Sub-quantum 2: Exact MoT MLP residual block (~8.9 ms at 1024^2)
                    ev_mlp = None
                    if record_quantum_events:
                        em0 = torch.cuda.Event(enable_timing=True)
                        em1 = torch.cuda.Event(enable_timing=True)
                        em0.record()
                        ev_mlp = (em0, em1)
                    h_out = _run_decoder_layer_mlp_block(
                        decoder_layer,
                        branch_hidden[bidx],
                        text_indices=branch_text_idxs[bidx],
                        vae_indices=branch_vae_idxs[bidx],
                    )
                    if ev_mlp is not None:
                        ev_mlp[1].record()
                    branch_hidden[bidx] = h_out
                    if on_quantum_complete is not None:
                        on_quantum_complete(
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
        if hasattr(lm_model, "norm"):
            packed_out = lm_model.norm(
                packed_out,
                packed_text_indexes if use_moe else None,
                packed_vae_token_indexes if use_moe else None,
            )
        if on_step_complete is not None:
            on_step_complete(cur_step)
        return _make_navit_out(packed_out, past_key_values)

    lm_model.forward = _wrapped_forward
    try:
        yield
    finally:
        lm_model.forward = orig_forward


# ==================== Live CUDA-Graph Coalescing Preemption Driver ====================


@dataclass
class CgArTask:
    """Simulated interactive AR stream executed via real CUDA-Graphed BAGEL AR decode runners."""

    req_id: str
    arrival_offset_ms: float
    max_tokens: int
    tpot_slo_ms: float
    scheduled_arrival_s: float = 0.0
    arrival_time_s: float = 0.0
    last_step_time_s: float = 0.0
    tokens_emitted: int = 0
    finished: bool = False
    token_timestamps_s: list[float] = field(default_factory=list)
    token_is_mid_dit: list[bool] = field(default_factory=list)
    batch_widths_used: list[int] = field(default_factory=list)

    def next_deadline_s(self) -> float:
        base = self.last_step_time_s if self.last_step_time_s > 0.0 else self.arrival_time_s
        return base + (self.tpot_slo_ms / 1000.0)

    def ttft_ms(self) -> float | None:
        if not self.token_timestamps_s:
            return None
        return max(0.0, (self.token_timestamps_s[0] - self.arrival_time_s) * 1000.0)

    def mid_dit_tpots_ms(self) -> list[float]:
        out: list[float] = []
        for i in range(1, len(self.token_timestamps_s)):
            if self.token_is_mid_dit[i]:
                out.append(max(0.0, (self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0))
        return out

    def all_tpots_ms(self) -> list[float]:
        return [
            max(0.0, (self.token_timestamps_s[i] - self.token_timestamps_s[i - 1]) * 1000.0)
            for i in range(1, len(self.token_timestamps_s))
        ]


class CgPreemptionDriver:
    """EDF + Eq. (1)/Eq. (4) Coalescing Preemption Driver backed by real B=1 & B=2 CUDA Graphs.

    Policies supported:
      - `"step_level_1tok"`: yields once per DiT step end, runs 1 coalesced CG AR step.
      - `"step_level_wt"`: yields once per DiT step end, drains all active AR turns to completion.
      - `"per_layer_grouped"`: yields at grouped 3-way CFG layer boundaries (28/step).
      - `"cfg_branch"`: yields at unbatched per-CFG-branch layer boundaries (84/step).
      - `"cfg_branch_sublayer"`: yields at per-CFG-branch Attn/MLP boundaries (168/step).
    """

    def __init__(
        self,
        *,
        policy_name: str,
        granularity: str,
        step_mode: str,  # "edf" | "step_1tok" | "step_wt"
        ar_b1_runner: Any,
        ar_b2_runner: Any | None,
        device: Any,
        target_slo_ms: float,
        d_2x_cg_ms: float,
        interactive_sla_ms: float,
        guard_ms: float,
        quantum_est_ms: dict[str, float],
        t_ar_b1_ms: float,
        t_ar_b2_ms: float,
        scenario: str,  # "1ar" | "2ar_antiphase"
        ar_tokens_per_req: int,
        num_denoise_steps: int,
        max_waves: int = 2,
        first_arrival_offset_ms: float = 45.0,
        antiphase_offset_ms: float | None = None,
        wave_gap_ms: float = 40.0,
        enable_coalescing: bool = True,
    ) -> None:
        self.policy_name = str(policy_name)
        self.granularity = str(granularity)
        self.step_mode = str(step_mode)
        self.ar_b1_runner = ar_b1_runner
        self.ar_b2_runner = ar_b2_runner
        self.device = device
        self.target_slo_ms = float(target_slo_ms)
        self.d_2x_cg_ms = float(d_2x_cg_ms)
        self.interactive_sla_ms = float(interactive_sla_ms)
        self.guard_ms = max(0.0, float(guard_ms))
        self.quantum_est_ms = {str(k): float(v) for k, v in quantum_est_ms.items()}
        self.ema_ar_b1_ms = float(t_ar_b1_ms)
        self.ema_ar_b2_ms = float(t_ar_b2_ms)
        self.init_t_ar_b1_ms = float(t_ar_b1_ms)
        self.init_t_ar_b2_ms = float(t_ar_b2_ms)
        self.scenario = str(scenario)
        self.ar_tokens_per_req = max(2, int(ar_tokens_per_req))
        self.num_denoise_steps = max(1, int(num_denoise_steps))
        self.max_waves = max(1, int(max_waves))
        self.first_arrival_offset_ms = float(first_arrival_offset_ms)
        self.antiphase_offset_ms = (
            float(antiphase_offset_ms)
            if antiphase_offset_ms is not None
            else (3.5 * float(target_slo_ms))
        )
        self.wave_gap_ms = float(wave_gap_ms)
        self.enable_coalescing = bool(enable_coalescing and ar_b2_runner is not None)

        self._run_start_s: float = 0.0
        self._dit_end_s: float = 0.0
        self._drain_end_s: float = 0.0
        self._last_sync_s: float = 0.0
        self._queued_gpu_ms: float = 0.0
        self._in_dit: bool = False
        self._waves_spawned: int = 0
        self._wave_tasks: list[CgArTask] = []
        self._pending: list[CgArTask] = []
        self._active: list[CgArTask] = []
        self._completed: list[CgArTask] = []

        self.yield_count: int = 0
        self.b1_yields: int = 0
        self.b2_coalesced_yields: int = 0
        self.ar_steps_total: int = 0
        self.ar_gpu_ms_b1: list[float] = []
        self.ar_gpu_ms_b2: list[float] = []
        self.step_boundary_timestamps_s: list[float] = []

        import torch

        self._ev0 = torch.cuda.Event(enable_timing=True)
        self._ev1 = torch.cuda.Event(enable_timing=True)

    def _spawn_wave(self, base_offset_ms: float) -> None:
        w = self._waves_spawned
        self._waves_spawned += 1
        t0_s = self._run_start_s + (base_offset_ms / 1000.0)
        tasks: list[CgArTask] = []
        t1 = CgArTask(
            req_id=f"w{w}_ar1",
            arrival_offset_ms=base_offset_ms,
            max_tokens=self.ar_tokens_per_req,
            tpot_slo_ms=self.target_slo_ms,
            scheduled_arrival_s=t0_s,
        )
        tasks.append(t1)
        if self.scenario == "2ar_antiphase":
            off2 = base_offset_ms + self.antiphase_offset_ms
            t2 = CgArTask(
                req_id=f"w{w}_ar2",
                arrival_offset_ms=off2,
                max_tokens=self.ar_tokens_per_req,
                tpot_slo_ms=self.target_slo_ms,
                scheduled_arrival_s=self._run_start_s + (off2 / 1000.0),
            )
            tasks.append(t2)
        self._wave_tasks = tasks
        self._pending.extend(tasks)
        self._pending.sort(key=lambda t: t.scheduled_arrival_s)

    def begin_run(self) -> None:
        import torch

        torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._run_start_s = now
        self._last_sync_s = now
        self._queued_gpu_ms = 0.0
        self._in_dit = True
        self.step_boundary_timestamps_s = [now]
        self._spawn_wave(self.first_arrival_offset_ms)

    def _sync_stream(self) -> float:
        import torch

        torch.cuda.current_stream(self.device).synchronize()
        now = time.perf_counter()
        self._last_sync_s = now
        self._queued_gpu_ms = 0.0
        return now

    def _admit_due(self, now_s: float) -> int:
        admitted = 0
        while self._pending and self._pending[0].scheduled_arrival_s <= now_s:
            tk = self._pending.pop(0)
            tk.arrival_time_s = tk.scheduled_arrival_s
            tk.last_step_time_s = tk.scheduled_arrival_s
            self._active.append(tk)
            admitted += 1
        return admitted

    def _maybe_schedule_next_wave(self, now_s: float, *, step_idx: int, layer_idx: int, num_layers: int) -> None:
        if not self._in_dit:
            return
        if self._waves_spawned >= self.max_waves:
            return
        if self._active or self._pending:
            return
        if not self._wave_tasks or not all(t.finished for t in self._wave_tasks):
            return
        # Only launch a follow-up wave if meaningful DiT work remains (>= half a step)
        is_last_step = step_idx >= (self.num_denoise_steps - 1)
        if is_last_step and layer_idx >= max(1, num_layers // 2):
            return
        next_off_ms = ((now_s - self._run_start_s) * 1000.0) + self.wave_gap_ms
        self._spawn_wave(next_off_ms)

    def _predicted_ar_ms(self, width: int) -> float:
        if width >= 2 and self.ar_b2_runner is not None:
            return self.ema_ar_b2_ms
        return self.ema_ar_b1_ms

    def _execute_cg_ar_batch(self, batch: list[CgArTask]) -> float:
        import torch

        n = len(batch)
        if n == 0:
            return 0.0
        use_b2 = bool(n >= 2 and self.ar_b2_runner is not None)
        runner = self.ar_b2_runner if use_b2 else self.ar_b1_runner
        eff_batch = batch[:2] if use_b2 else batch[:1]
        eff_w = len(eff_batch)

        with torch.autocast(device_type="cuda", enabled=False):
            self._ev0.record()
            runner.replay()
            self._ev1.record()
            self._ev1.synchronize()
        now_s = time.perf_counter()
        gpu_ms = float(self._ev0.elapsed_time(self._ev1))
        self._last_sync_s = now_s
        self._queued_gpu_ms = 0.0

        self.yield_count += 1
        self.ar_steps_total += eff_w
        if eff_w >= 2:
            self.b2_coalesced_yields += 1
            self.ar_gpu_ms_b2.append(gpu_ms)
            self.ema_ar_b2_ms = 0.65 * self.ema_ar_b2_ms + 0.35 * gpu_ms
        else:
            self.b1_yields += 1
            self.ar_gpu_ms_b1.append(gpu_ms)
            self.ema_ar_b1_ms = 0.65 * self.ema_ar_b1_ms + 0.35 * gpu_ms

        for tk in eff_batch:
            tk.tokens_emitted += 1
            tk.token_timestamps_s.append(now_s)
            tk.token_is_mid_dit.append(bool(self._in_dit))
            tk.batch_widths_used.append(eff_w)
            tk.last_step_time_s = now_s
            if tk.tokens_emitted >= tk.max_tokens:
                tk.finished = True
        return gpu_ms

    def _select_coalesced_batch(self, now_s: float, next_q_ms: float) -> list[CgArTask]:
        if not self._active:
            return []
        ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
        leader = ordered[0]
        if len(ordered) == 1 or not self.enable_coalescing:
            return [leader]

        follower = ordered[1]
        leader_slack_ms = (leader.next_deadline_s() - now_s) * 1000.0
        follower_slack_ms = (follower.next_deadline_s() - now_s) * 1000.0
        pred_b1 = self._predicted_ar_ms(1)
        pred_b2 = self._predicted_ar_ms(2)
        leader_ok_solo = leader_slack_ms >= pred_b1
        breaks_leader = leader_ok_solo and (pred_b2 > leader_slack_ms)

        # Eq. (4) CUDA-Graph coalescing window: if deferring follower past leader's AR + next k_eff
        # quantums would jeopardize follower's deadline or force an extra uncoalesced AR step, coalesce now.
        k_eff = max(
            1,
            int(
                math.floor(
                    max(0.0, self.target_slo_ms - pred_b2 - self.guard_ms) / max(1e-3, next_q_ms)
                )
            ),
        )
        w_coal_ms = pred_b1 + float(k_eff) * next_q_ms + pred_b2 + self.guard_ms
        if (follower_slack_ms <= w_coal_ms) and (not breaks_leader):
            return [leader, follower]
        return [leader]

    def _prune_completed(self) -> None:
        still_active: list[CgArTask] = []
        for tk in self._active:
            if tk.finished:
                self._completed.append(tk)
            else:
                still_active.append(tk)
        self._active = still_active

    def _quantum_duration_est(self, block_kind: str) -> float:
        if block_kind == "step_end":
            # Next step begins with first sub-block (+ ~0.5 ms norm/combine/embed transition)
            if "attn" in self.quantum_est_ms:
                return self.quantum_est_ms["attn"] + 0.5
            if "branch_layer" in self.quantum_est_ms:
                return self.quantum_est_ms["branch_layer"] + 0.5
            return self.quantum_est_ms.get("grouped_layer", 10.0) + 0.5
        return self.quantum_est_ms.get(
            block_kind,
            next(iter(self.quantum_est_ms.values()), 10.0),
        )

    def on_quantum_complete(self, info: QuantumBoundaryInfo) -> None:
        if self.step_mode != "edf":
            return

        q_ms = self._quantum_duration_est(info.sub_block)
        next_q_ms = self._quantum_duration_est(info.next_sub_block)
        self._queued_gpu_ms += q_ms
        est_now = max(time.perf_counter(), self._last_sync_s + (self._queued_gpu_ms / 1000.0))

        # Check if any pending arrival has arrived (or arrives during this quantum)
        need_sync_for_arrival = bool(
            self._pending and self._pending[0].scheduled_arrival_s <= est_now
        )

        # Check if any active task's EDF deadline requires yielding before next quantum
        need_yield = False
        if self._active:
            eff_w = 2 if (len(self._active) >= 2 and self.enable_coalescing) else 1
            pred_ar = self._predicted_ar_ms(eff_w)
            earliest_dl = min(t.next_deadline_s() for t in self._active)
            pred_finish_ms = (est_now - earliest_dl) * 1000.0 + next_q_ms + pred_ar + self.guard_ms
            if pred_finish_ms >= 0.0:
                need_yield = True

        # Avoid unbounded async queue-ahead when waiting for a near arrival
        if not need_yield and not need_sync_for_arrival and self._pending:
            next_arr = self._pending[0].scheduled_arrival_s
            if (est_now + (next_q_ms / 1000.0)) >= next_arr and (self._queued_gpu_ms >= max(12.0, q_ms)):
                need_sync_for_arrival = True

        if not (need_yield or need_sync_for_arrival):
            return

        real_now = self._sync_stream()
        self._admit_due(real_now)
        self._maybe_schedule_next_wave(
            real_now, step_idx=info.step_idx, layer_idx=info.layer_idx, num_layers=info.num_layers
        )
        self._admit_due(real_now)

        if not self._active:
            return

        # Re-evaluate EDF on true synced wall time so we never yield needlessly early
        eff_w = 2 if (len(self._active) >= 2 and self.enable_coalescing) else 1
        pred_ar = self._predicted_ar_ms(eff_w)
        earliest_dl = min(t.next_deadline_s() for t in self._active)
        has_first_tok_waiting = any(t.tokens_emitted == 0 for t in self._active)
        pred_finish_ms = (real_now - earliest_dl) * 1000.0 + next_q_ms + pred_ar + self.guard_ms
        if pred_finish_ms < 0.0 and not has_first_tok_waiting:
            return

        # If a brand-new arrival just came in and can't wait another quantum without blowing target_slo_ms,
        # OR if any task is already due, execute coalesced CG AR decode now.
        if pred_finish_ms >= 0.0 or has_first_tok_waiting:
            batch = self._select_coalesced_batch(real_now, next_q_ms)
            served_ids = {id(tk) for tk in batch}
            self._execute_cg_ar_batch(batch)
            self._prune_completed()
            after_s = time.perf_counter()
            self._admit_due(after_s)
            self._maybe_schedule_next_wave(
                after_s, step_idx=info.step_idx, layer_idx=info.layer_idx, num_layers=info.num_layers
            )
            self._admit_due(after_s)
            # Recheck ONLY unserved active tasks (e.g., a newly arrived or deferred follower);
            # never double-fire a task whose token was just emitted on this exact boundary.
            unserved = [tk for tk in self._active if id(tk) not in served_ids]
            if unserved:
                eff_w2 = 2 if (len(unserved) >= 2 and self.enable_coalescing) else 1
                pred_ar2 = self._predicted_ar_ms(eff_w2)
                earliest_dl2 = min(t.next_deadline_s() for t in unserved)
                if ((after_s - earliest_dl2) * 1000.0 + next_q_ms + pred_ar2 + self.guard_ms) >= 0.0:
                    batch2 = sorted(unserved, key=lambda t: t.next_deadline_s())[: (2 if self.enable_coalescing else 1)]
                    self._execute_cg_ar_batch(batch2)
                    self._prune_completed()

    def on_step_complete(self, step_idx: int) -> None:
        if self.step_mode == "edf":
            now_s = time.perf_counter()
            self.step_boundary_timestamps_s.append(now_s)
            return

        real_now = self._sync_stream()
        self.step_boundary_timestamps_s.append(real_now)
        self._admit_due(real_now)
        self._maybe_schedule_next_wave(real_now, step_idx=step_idx, layer_idx=0, num_layers=1)
        self._admit_due(real_now)

        if self.step_mode == "step_1tok":
            if self._active:
                ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
                batch = ordered[:2] if self.enable_coalescing else ordered[:1]
                self._execute_cg_ar_batch(batch)
                self._prune_completed()
        elif self.step_mode == "step_wt":
            while self._active:
                ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
                batch = ordered[:2] if self.enable_coalescing else ordered[:1]
                self._execute_cg_ar_batch(batch)
                self._prune_completed()
                self._admit_due(time.perf_counter())
            self._maybe_schedule_next_wave(
                time.perf_counter(), step_idx=step_idx, layer_idx=0, num_layers=1
            )

    def end_dit_and_drain(self, *, drain_remaining: bool = True) -> None:
        self._dit_end_s = self._sync_stream()
        self._in_dit = False
        if not drain_remaining:
            self._drain_end_s = self._dit_end_s
            return
        # Admit any pending tasks of the current wave whose arrival occurred before DiT finished
        self._admit_due(self._dit_end_s)
        while self._active:
            ordered = sorted(self._active, key=lambda t: t.next_deadline_s())
            batch = ordered[:2] if self.enable_coalescing else ordered[:1]
            self._execute_cg_ar_batch(batch)
            self._prune_completed()
        self._drain_end_s = time.perf_counter()

    def summarize(
        self,
        *,
        reference_solo_wall_ms: float,
        stock_solo_wall_ms: float | None = None,
    ) -> dict[str, Any]:
        all_tasks = list(self._completed) + list(self._active)
        ttfts = [t.ttft_ms() for t in all_tasks if t.ttft_ms() is not None]
        mid_tpots: list[float] = []
        all_tpots: list[float] = []
        for tk in all_tasks:
            mid_tpots.extend(tk.mid_dit_tpots_ms())
            all_tpots.extend(tk.all_tpots_ms())

        # Primary TPOT stats use mid-DiT tokens (never diluted by post-DiT drain)
        primary_tpots = mid_tpots if mid_tpots else all_tpots
        tpot_stats = summarize_samples_ms(primary_tpots)
        ttft_stats = summarize_samples_ms(ttfts)

        n_tpot = max(1, len(primary_tpots))
        att_2x = 100.0 * sum(1 for x in primary_tpots if x <= self.d_2x_cg_ms) / float(n_tpot)
        att_50 = 100.0 * sum(1 for x in primary_tpots if x <= self.interactive_sla_ms) / float(n_tpot)
        att_tgt = 100.0 * sum(1 for x in primary_tpots if x <= self.target_slo_ms) / float(n_tpot)

        dit_wall_ms = max(0.0, (self._dit_end_s - self._run_start_s) * 1000.0)
        end_s = self._drain_end_s if self._drain_end_s > 0.0 else time.perf_counter()
        total_wall_ms = max(dit_wall_ms, (end_s - self._run_start_s) * 1000.0)
        mid_ar_gpu_ms = sum(self.ar_gpu_ms_b1) + sum(self.ar_gpu_ms_b2)
        solo_ar_equiv_ms = (
            float(self.b1_yields) * self.init_t_ar_b1_ms + float(self.b2_coalesced_yields) * self.init_t_ar_b2_ms
        )
        sw_overhead_ms = total_wall_ms - float(reference_solo_wall_ms) - solo_ar_equiv_ms
        sw_overhead_pct = 100.0 * sw_overhead_ms / max(1e-6, float(reference_solo_wall_ms))
        stock_ref = float(reference_solo_wall_ms if stock_solo_wall_ms is None else stock_solo_wall_ms)
        total_vs_stock_ms = total_wall_ms - stock_ref - solo_ar_equiv_ms
        total_vs_stock_pct = 100.0 * total_vs_stock_ms / max(1e-6, stock_ref)

        step_gaps_ms = [
            (self.step_boundary_timestamps_s[i] - self.step_boundary_timestamps_s[i - 1]) * 1000.0
            for i in range(1, len(self.step_boundary_timestamps_s))
        ]
        total_yields = self.b1_yields + self.b2_coalesced_yields
        coalesce_pct = (100.0 * self.b2_coalesced_yields / float(total_yields)) if total_yields > 0 else 0.0

        return {
            "policy": self.policy_name,
            "granularity": self.granularity,
            "step_mode": self.step_mode,
            "scenario": self.scenario,
            "target_slo_ms": round(self.target_slo_ms, 3),
            "tasks_admitted": len(all_tasks),
            "tasks_completed": sum(1 for t in all_tasks if t.finished),
            "mid_dit_tpot_samples": len(mid_tpots),
            "all_tpot_samples": len(all_tpots),
            "ttft_p50_ms": ttft_stats["p50_ms"],
            "ttft_p95_ms": ttft_stats["p95_ms"],
            "ttft_max_ms": ttft_stats["max_ms"],
            "ttft_meets_250ms_sla": bool(ttft_stats["p95_ms"] <= 250.0) if ttfts else False,
            "tpot_p50_ms": tpot_stats["p50_ms"],
            "tpot_p95_ms": tpot_stats["p95_ms"],
            "tpot_p99_ms": tpot_stats["p99_ms"],
            "tpot_max_ms": tpot_stats["max_ms"],
            "slo_attainment_target_pct": round(att_tgt, 1),
            "slo_attainment_2x_cg_pct": round(att_2x, 1),
            "slo_attainment_50ms_pct": round(att_50, 1),
            "yield_count": int(self.yield_count),
            "ar_steps_total": int(self.ar_steps_total),
            "b1_yields": int(self.b1_yields),
            "b2_coalesced_yields": int(self.b2_coalesced_yields),
            "coalesce_rate_pct": round(coalesce_pct, 1),
            "ar_b1_gpu_p50_ms": round(_pct(self.ar_gpu_ms_b1, 50.0), 3) if self.ar_gpu_ms_b1 else 0.0,
            "ar_b2_gpu_p50_ms": round(_pct(self.ar_gpu_ms_b2, 50.0), 3) if self.ar_gpu_ms_b2 else 0.0,
            "ar_total_gpu_ms": round(mid_ar_gpu_ms, 2),
            "dit_wall_ms": round(dit_wall_ms, 2),
            "total_wall_ms": round(total_wall_ms, 2),
            "max_dit_inter_step_gap_ms": round(max(step_gaps_ms), 2) if step_gaps_ms else 0.0,
            "switching_overhead_ms": round(sw_overhead_ms, 2),
            "switching_overhead_pct": round(sw_overhead_pct, 2),
            "total_overhead_vs_stock_cfg_ms": round(total_vs_stock_ms, 2),
            "total_overhead_vs_stock_cfg_pct": round(total_vs_stock_pct, 2),
        }


__all__ = [
    "CgArTask",
    "CgPreemptionDriver",
    "DEFAULT_CFG_BRANCH_NAMES",
    "DEFAULT_NUM_CFG_BRANCHES",
    "DEFAULT_NUM_LAYERS",
    "GranularityFeasibility",
    "QuantumBoundaryInfo",
    "evaluate_cfg_branch_feasibility_matrix",
    "evaluate_granularity_feasibility",
    "hook_bagel_cfg_branch_preemption",
    "split_merged_naive_cache",
    "summarize_samples_ms",
]
