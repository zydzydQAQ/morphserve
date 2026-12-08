"""Branch 3: Standalone 1xA100 CUDA-Graph / `torch.compile` M4 Preemption Sensitivity Probe.

Self-contained, zero-intrusion 1xA100 microbenchmark loading real `BAGEL-7B-MoT` weights
(or `--synthetic` analytical CPU mode for fast unit tests) to measure:

  (a) CUDA-Graphed 28-layer BAGEL AR decode `T_0` across `B in {1, 2, 4, 8}` using static
      pre-allocated BF16 KV buffers (default `ctx_len = 1024`) vs Eager Python dispatch
      (`~50.7 ms/tok`), isolating pure GPU HBM-bandwidth decode latency (`~11-16 ms/tok`)
      and measuring true HBM-bandwidth `[B, d]` microbatching speedup without the ~39 ms
      host Python dispatch tax.
  (b) Real M4 `k`-layer temporal preemption feasibility & live interleaved latency between
      actual `BAGEL-7B-MoT` DiT layers at `512x512` and `1024x1024` under TWO SLO regimes:
        1. Interactive human-reading SLA (`D_ar = 50.0 ms`): verifies Eq. (3) yields
           feasible `k >= 1` meeting 50 ms TPOT while step-level preemption (~289 ms+)
           misses by ~5.8x.
        2. Strict relative `D_ar = 2.0 * T_0_cudagraph`: explicitly quantifies the physical
           boundary `t_lay > D_ar - t_ar - t_grd` where layer-boundary preemption becomes
           infeasible at `1024x1024` and requires intra-layer or disaggregated execution.
  (c) Optional Innovation-1 `batch_invariant_decode` Triton GEMM overhead across
      `B in {1, 2, 4, 8}` relative to CUDA-Graphed stock cuBLAS AR decode, plus transparent
      exactness reporting: BOTH `B=1..8` self-consistency (`max_abs_diff`, `bit_exact`,
      `argmax_match_pct`) AND `triton` vs `stock cuBLAS` delta at `B=1`.

Handles CUDA Graph capture edge cases cleanly (side-stream warmup, static input/output/KV
tensors, automatic fallback to `torch.compile(mode="reduce-overhead")` with explicit
`capture_backend` telemetry) and completes in < 3 minutes on 1xA100 40GB.

Usage (inside Kairos 1x1 A100 container):
  PYTHONPATH=python python3 -m morphserve.bench.probe_m4_cudagraph_sensitivity \
    --model-dir /shared/data/MORPHSERVE/models/BAGEL-7B-MoT \
    --batch-sizes "1,2,4,8" \
    --ctx-len 1024 \
    --resolutions "512,1024" \
    --output-json /shared/output/morphserve/branch3_m4_cudagraph_sensitivity.json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

DEFAULT_MODEL_DIR = "/shared/data/MORPHSERVE/models/BAGEL-7B-MoT"
DEFAULT_BATCH_SIZES = "1,2,4,8"
DEFAULT_RESOLUTIONS = "512,1024"
DEFAULT_CTX_LEN = 1024
DEFAULT_INTERACTIVE_SLA_MS = 50.0
DEFAULT_CUDAGRAPH_GUARD_MS = 2.0
DEFAULT_NUM_LAYERS = 28


# ==================== Pure-Python Helpers (Zero Torch Import for Unit Tests) ====================


def _percentile(values: Sequence[float], q: float) -> float:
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


def parse_csv_ints(raw: str, *, name: str = "values") -> list[int]:
    if not raw or not str(raw).strip():
        raise ValueError(f"{name} must be non-empty")
    out: list[int] = []
    for tok in str(raw).split(","):
        t = tok.strip()
        if not t:
            continue
        val = int(t)
        if val <= 0:
            raise ValueError(f"{name} entries must be positive, got {val}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError(f"no valid integers parsed for {name} from {raw!r}")
    return out


@dataclass(frozen=True)
class Eq3FeasibilityResult:
    """Analytical Eq. (3) M4 layer-boundary preemption feasibility & boundary quantification."""

    regime_name: str
    d_ar_ms: float
    t_ar_ms: float
    t_lay_ms: float
    t_grd_ms: float
    num_layers: int
    budget_ms: float
    raw_k_float: float
    raw_k_floor: int
    feasible_layer_boundary: bool
    k_clamped: int
    predicted_worst_case_tpot_ms: float
    predicted_meets_slo: bool
    step_level_tpot_ms: float
    step_level_slo_miss_ratio_x: float
    boundary_shortfall_ms: float
    infeasibility_reason: str
    recommended_execution_strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_eq3_feasibility(
    *,
    regime_name: str,
    d_ar_ms: float,
    t_ar_ms: float,
    t_lay_ms: float,
    t_grd_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> Eq3FeasibilityResult:
    """Evaluate MorphServe Eq. (3): `k = floor((D_ar - t_ar - t_grd) / t_lay)`.

    Explicitly separates:
      - `feasible_layer_boundary`: True iff `t_lay <= D_ar - t_ar - t_grd` (i.e., `raw_k_floor >= 1`),
      - `k_clamped`: controller runtime chunk size clamped to `[1, num_layers]`,
      - `boundary_shortfall_ms`: `max(0.0, t_lay - (D_ar - t_ar - t_grd))`, quantifying by how much
        a single DiT layer exceeds the available preemption budget when infeasible.
    """
    d_ar = float(d_ar_ms)
    t_ar = float(t_ar_ms)
    t_lay = float(t_lay_ms)
    t_grd = max(0.0, float(t_grd_ms))
    n_layers = max(1, int(num_layers))
    if d_ar <= 0.0 or t_ar <= 0.0 or t_lay <= 0.0:
        raise ValueError("d_ar_ms, t_ar_ms, and t_lay_ms must be strictly positive")

    budget_ms = d_ar - t_ar - t_grd
    raw_k_float = budget_ms / t_lay
    raw_k_floor = int(math.floor(raw_k_float))
    feasible = bool(budget_ms >= t_lay and raw_k_floor >= 1)
    k_clamped = max(1, min(n_layers, raw_k_floor))

    # Worst-case inter-token interval when interleaving every `k_clamped` DiT layers:
    # waiting up to `k_clamped` DiT layers + executing 1 AR decode step (+ guard jitter).
    predicted_wc_tpot_ms = (float(k_clamped) * t_lay) + t_ar + t_grd
    predicted_meets_slo = bool(feasible and (predicted_wc_tpot_ms <= d_ar + 1e-9))

    step_level_tpot_ms = (float(n_layers) * t_lay) + t_ar
    step_miss_ratio = step_level_tpot_ms / d_ar
    shortfall_ms = max(0.0, t_lay - budget_ms)

    if feasible:
        reason = ""
        strategy = f"m4_layer_chunk_preemption(k={k_clamped})"
    else:
        reason = "t_lay_exceeds_d_ar_minus_t_ar_minus_t_grd"
        strategy = "intra_layer_preemption_or_disaggregated_execution"

    return Eq3FeasibilityResult(
        regime_name=str(regime_name),
        d_ar_ms=round(d_ar, 3),
        t_ar_ms=round(t_ar, 3),
        t_lay_ms=round(t_lay, 3),
        t_grd_ms=round(t_grd, 3),
        num_layers=n_layers,
        budget_ms=round(budget_ms, 3),
        raw_k_float=round(raw_k_float, 4),
        raw_k_floor=raw_k_floor,
        feasible_layer_boundary=feasible,
        k_clamped=k_clamped,
        predicted_worst_case_tpot_ms=round(predicted_wc_tpot_ms, 3),
        predicted_meets_slo=predicted_meets_slo,
        step_level_tpot_ms=round(step_level_tpot_ms, 3),
        step_level_slo_miss_ratio_x=round(step_miss_ratio, 3),
        boundary_shortfall_ms=round(shortfall_ms, 3),
        infeasibility_reason=reason,
        recommended_execution_strategy=strategy,
    )


def evaluate_dual_slo_regimes(
    *,
    t0_cudagraph_ms: float,
    t_lay_ms: float,
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    guard_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> dict[str, dict[str, Any]]:
    """Evaluate BOTH SLO regimes (`D_ar = 50 ms` AND `D_ar = 2 * T_0_cudagraph`) plus zero-guard limit."""
    d_50 = evaluate_eq3_feasibility(
        regime_name="interactive_sla_50ms",
        d_ar_ms=interactive_sla_ms,
        t_ar_ms=t0_cudagraph_ms,
        t_lay_ms=t_lay_ms,
        t_grd_ms=guard_ms,
        num_layers=num_layers,
    )
    d_2x = evaluate_eq3_feasibility(
        regime_name="strict_2x_cudagraph_t0",
        d_ar_ms=2.0 * float(t0_cudagraph_ms),
        t_ar_ms=t0_cudagraph_ms,
        t_lay_ms=t_lay_ms,
        t_grd_ms=guard_ms,
        num_layers=num_layers,
    )
    d_2x_zero_guard = evaluate_eq3_feasibility(
        regime_name="strict_2x_cudagraph_t0_zero_guard",
        d_ar_ms=2.0 * float(t0_cudagraph_ms),
        t_ar_ms=t0_cudagraph_ms,
        t_lay_ms=t_lay_ms,
        t_grd_ms=0.0,
        num_layers=num_layers,
    )
    return {
        "interactive_sla_50ms": d_50.to_dict(),
        "strict_2x_cudagraph_t0": d_2x.to_dict(),
        "strict_2x_cudagraph_t0_zero_guard": d_2x_zero_guard.to_dict(),
    }


# ==================== Static-KV BAGEL AR Decode & CUDA Graph / torch.compile Capture ====================


def _call_linear_maybe_tuple(mod: Any, x: Any, *, use_batch_invariant: bool) -> Any:
    if use_batch_invariant:
        from morphserve.kernels.batch_invariant_gemm import apply_batch_invariant_linear

        out, _ = apply_batch_invariant_linear(mod, x, return_tuple=True)
        return out
    res = mod(x)
    return res[0] if isinstance(res, tuple) else res


def _call_mlp_maybe_bi(mlp_mod: Any, x: Any, *, use_batch_invariant: bool) -> Any:
    if use_batch_invariant:
        from morphserve.kernels.batch_invariant_gemm import apply_batch_invariant_mlp

        return apply_batch_invariant_mlp(mlp_mod, x)
    res = mlp_mod(x)
    return res[0] if isinstance(res, tuple) else res


def _call_lm_head_maybe_bi(lm_head: Any, x: Any, *, use_batch_invariant: bool) -> Any:
    if use_batch_invariant:
        from morphserve.kernels.batch_invariant_gemm import apply_batch_invariant_linear

        return apply_batch_invariant_linear(lm_head, x, return_tuple=False)
    res = lm_head(x)
    return res[0] if isinstance(res, tuple) else res


def _deterministic_row_kv(
    *,
    layer_idx: int,
    row_idx: int,
    num_kv_heads: int,
    ctx_len: int,
    head_dim: int,
    device: Any,
    dtype: Any,
    seed: int = 2026,
) -> tuple[Any, Any]:
    """Generate identical per-(layer, row) KV cache tensors regardless of batch size B."""
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 1009 * int(layer_idx) + 17 * int(row_idx))
    k = torch.randn((num_kv_heads, ctx_len, head_dim), generator=gen, device=device, dtype=dtype) * 0.05
    v = torch.randn((num_kv_heads, ctx_len, head_dim), generator=gen, device=device, dtype=dtype) * 0.05
    return k, v


class _StaticKvBagelArRunner:
    """Zero-allocation 28-layer `BAGEL-7B-MoT` AR decode runner with CUDA Graph / `torch.compile` capture."""

    def __init__(
        self,
        pipeline: Any,
        *,
        batch_size: int,
        ctx_len: int,
        device: Any,
        use_batch_invariant: bool = False,
        seed: int = 2026,
        row_indices: Sequence[int] | None = None,
    ) -> None:
        import torch

        self.pipeline = pipeline
        self.lm_model = pipeline.bagel.language_model.model
        self.lm_head = pipeline.bagel.language_model.lm_head
        self.layers = list(self.lm_model.layers)
        self.num_layers = len(self.layers)
        self.batch_size = int(batch_size)
        self.ctx_len = int(ctx_len)
        self.device = device
        self.use_batch_invariant = bool(use_batch_invariant)
        self.dtype = torch.bfloat16

        first_attn = self.layers[0].self_attn
        self.num_heads = int(first_attn.num_heads)
        self.num_kv_heads = int(first_attn.num_kv_heads)
        self.head_dim = int(first_attn.head_dim)
        self.q_size = int(first_attn.q_size)
        self.kv_size = int(first_attn.kv_size)
        self.sm_scale = 1.0 / math.sqrt(float(self.head_dim))
        self.use_gqa = self.num_heads != self.num_kv_heads
        self.vocab_size = int(self.lm_head.weight.shape[0])

        rows = list(range(self.batch_size)) if row_indices is None else [int(i) for i in row_indices]
        if len(rows) != self.batch_size:
            raise ValueError("row_indices length must equal batch_size")
        self.row_indices = rows

        # Precompute static RoPE cos/sin table so graph capture sees zero dynamic cache extension.
        max_pos = self.ctx_len + 64
        pos_grid = torch.arange(max_pos, dtype=torch.long, device=self.device).unsqueeze(0)
        dummy_h = torch.zeros((1, max_pos, self.q_size), dtype=self.dtype, device=self.device)
        with torch.inference_mode():
            cos_full, sin_full = self.lm_model.rotary_emb(dummy_h, pos_grid)
        half_d = self.head_dim // 2
        self.cos_table = cos_full.squeeze(0)[..., :half_d].contiguous()
        self.sin_table = sin_full.squeeze(0)[..., :half_d].contiguous()
        del dummy_h, pos_grid, cos_full, sin_full

        # Static input / output / KV buffers
        self.static_tokens = torch.tensor(
            [(1000 + 37 * r) % max(16, self.vocab_size) for r in rows],
            dtype=torch.long,
            device=self.device,
        )
        self.static_pos_ids = torch.full((self.batch_size,), self.ctx_len - 1, dtype=torch.long, device=self.device)
        self.static_write_slot = torch.tensor([self.ctx_len - 1], dtype=torch.long, device=self.device)

        self.k_caches: list[Any] = []
        self.v_caches: list[Any] = []
        for lidx in range(self.num_layers):
            kc = torch.empty((self.batch_size, self.num_kv_heads, self.ctx_len, self.head_dim), dtype=self.dtype, device=self.device)
            vc = torch.empty((self.batch_size, self.num_kv_heads, self.ctx_len, self.head_dim), dtype=self.dtype, device=self.device)
            for bi, ridx in enumerate(rows):
                rk, rv = _deterministic_row_kv(
                    layer_idx=lidx,
                    row_idx=ridx,
                    num_kv_heads=self.num_kv_heads,
                    ctx_len=self.ctx_len,
                    head_dim=self.head_dim,
                    device=self.device,
                    dtype=self.dtype,
                    seed=seed,
                )
                kc[bi].copy_(rk)
                vc[bi].copy_(rv)
            self.k_caches.append(kc)
            self.v_caches.append(vc)

        self.static_logits_out = torch.empty((self.batch_size, self.vocab_size), dtype=self.dtype, device=self.device)
        self.static_next_tokens_out = torch.empty((self.batch_size,), dtype=torch.long, device=self.device)

        # Detect whether SDPA supports `enable_gqa=True` once upfront.
        self._sdpa_supports_gqa = self._probe_sdpa_gqa()

        self.capture_backend: str = "uninitialized"
        self.cuda_graph: Any = None
        self.compiled_fn: Any = None
        self.capture_error: str = ""
        self.compile_error: str = ""

    def _probe_sdpa_gqa(self) -> bool:
        import torch
        import torch.nn.functional as F

        if not self.use_gqa:
            return False
        try:
            q = torch.zeros((1, self.num_heads, 1, self.head_dim), dtype=self.dtype, device=self.device)
            k = torch.zeros((1, self.num_kv_heads, 16, self.head_dim), dtype=self.dtype, device=self.device)
            _ = F.scaled_dot_product_attention(q, k, k, is_causal=False, scale=self.sm_scale, enable_gqa=True)
            return True
        except TypeError:
            return False

    def step_eager_static(self) -> None:
        """Execute ONE 28-layer static-KV AR decode step writing into `static_logits_out` & `static_next_tokens_out`."""
        import torch
        import torch.nn.functional as F

        bsz = self.batch_size
        from morphserve.kernels import apply_batch_invariant_rmsnorm

        use_bi = self.use_batch_invariant
        hidden = self.lm_model.embed_tokens(self.static_tokens)
        if hidden.dtype != self.dtype:
            hidden = hidden.to(self.dtype)
        cos_h = self.cos_table.index_select(0, self.static_pos_ids)
        sin_h = self.sin_table.index_select(0, self.static_pos_ids)

        for lidx, decoder_layer in enumerate(self.layers):
            attn_mod = decoder_layer.self_attn
            normed = (
                apply_batch_invariant_rmsnorm(decoder_layer.input_layernorm, hidden)
                if use_bi
                else decoder_layer.input_layernorm(hidden)
            )
            qkv = _call_linear_maybe_tuple(attn_mod.qkv_proj, normed, use_batch_invariant=use_bi)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = attn_mod.q_norm(q.view(bsz, self.num_heads, self.head_dim).to(torch.float32))
            k = attn_mod.k_norm(k.view(bsz, self.num_kv_heads, self.head_dim).to(torch.float32))
            v = v.view(bsz, self.num_kv_heads, self.head_dim)

            q = attn_mod.rotary_op(q.to(cos_h.dtype).unsqueeze(0), cos_h, sin_h).squeeze(0).to(self.dtype)
            k = attn_mod.rotary_op(k.to(cos_h.dtype).unsqueeze(0), cos_h, sin_h).squeeze(0).to(self.dtype)
            if v.dtype != self.dtype:
                v = v.to(self.dtype)

            # In-place static KV slot update (zero allocation, full `ctx_len` HBM KV read)
            kc = self.k_caches[lidx]
            vc = self.v_caches[lidx]
            kc.index_copy_(2, self.static_write_slot, k.unsqueeze(2))
            vc.index_copy_(2, self.static_write_slot, v.unsqueeze(2))

            q4 = q.unsqueeze(2)  # [B, H_q, 1, D_h]
            if use_bi and bsz > 1:
                row_outs = []
                for bi in range(bsz):
                    q_r, k_r, v_r = q4[bi : bi + 1], kc[bi : bi + 1], vc[bi : bi + 1]
                    if self._sdpa_supports_gqa:
                        row_outs.append(
                            F.scaled_dot_product_attention(
                                q_r, k_r, v_r, dropout_p=0.0, is_causal=False, scale=self.sm_scale, enable_gqa=True
                            )
                        )
                    elif self.use_gqa:
                        rep = self.num_heads // self.num_kv_heads
                        row_outs.append(
                            F.scaled_dot_product_attention(
                                q_r, k_r.repeat_interleave(rep, dim=1), v_r.repeat_interleave(rep, dim=1),
                                dropout_p=0.0, is_causal=False, scale=self.sm_scale,
                            )
                        )
                    else:
                        row_outs.append(
                            F.scaled_dot_product_attention(q_r, k_r, v_r, dropout_p=0.0, is_causal=False, scale=self.sm_scale)
                        )
                attn_out = torch.cat(row_outs, dim=0)
            elif self._sdpa_supports_gqa:
                attn_out = F.scaled_dot_product_attention(
                    q4, kc, vc, dropout_p=0.0, is_causal=False, scale=self.sm_scale, enable_gqa=True
                )
            elif self.use_gqa:
                rep = self.num_heads // self.num_kv_heads
                attn_out = F.scaled_dot_product_attention(
                    q4,
                    kc.repeat_interleave(rep, dim=1),
                    vc.repeat_interleave(rep, dim=1),
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.sm_scale,
                )
            else:
                attn_out = F.scaled_dot_product_attention(q4, kc, vc, dropout_p=0.0, is_causal=False, scale=self.sm_scale)

            attn_packed = attn_out.squeeze(2).reshape(bsz, self.q_size)
            attn_proj = _call_linear_maybe_tuple(attn_mod.o_proj, attn_packed, use_batch_invariant=use_bi)
            hidden = hidden + attn_proj
            post_norm = (
                apply_batch_invariant_rmsnorm(decoder_layer.post_attention_layernorm, hidden)
                if use_bi
                else decoder_layer.post_attention_layernorm(hidden)
            )
            mlp_out = _call_mlp_maybe_bi(decoder_layer.mlp, post_norm, use_batch_invariant=use_bi)
            hidden = hidden + mlp_out

        normed_h = apply_batch_invariant_rmsnorm(self.lm_model.norm, hidden) if use_bi else self.lm_model.norm(hidden)
        logits = _call_lm_head_maybe_bi(self.lm_head, normed_h, use_batch_invariant=use_bi)
        self.static_logits_out.copy_(logits)
        self.static_next_tokens_out.copy_(torch.argmax(logits, dim=-1))

    def capture(self, *, warmup_iters: int = 3, allow_compile_fallback: bool = True) -> str:
        """Capture `step_eager_static` in a CUDA Graph on a side stream, with `torch.compile` fallback."""
        import torch

        # Priority 1: Native `torch.cuda.CUDAGraph` on a dedicated side stream
        try:
            capture_stream = torch.cuda.Stream(device=self.device)
            torch.cuda.synchronize(self.device)
            with torch.inference_mode(), torch.cuda.stream(capture_stream):
                for _ in range(max(2, int(warmup_iters))):
                    self.step_eager_static()
            torch.cuda.current_stream(self.device).wait_stream(capture_stream)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(g, stream=capture_stream):
                self.step_eager_static()
            torch.cuda.synchronize(self.device)
            self.cuda_graph = g
            self.capture_backend = "cuda_graph"
            return self.capture_backend
        except Exception as exc:
            self.capture_error = f"{type(exc).__name__}: {exc}"
            self.cuda_graph = None

        # Priority 2: `torch.compile(mode="reduce-overhead")` fallback
        if allow_compile_fallback and hasattr(torch, "compile"):
            try:
                fn = torch.compile(self.step_eager_static, mode="reduce-overhead", fullgraph=False)
                with torch.inference_mode():
                    for _ in range(max(2, int(warmup_iters))):
                        fn()
                torch.cuda.synchronize(self.device)
                self.compiled_fn = fn
                self.capture_backend = "torch_compile_reduce_overhead"
                return self.capture_backend
            except Exception as exc:
                self.compile_error = f"{type(exc).__name__}: {exc}"
                self.compiled_fn = None

        self.capture_backend = "eager_static_kv_fallback"
        return self.capture_backend

    def replay(self) -> None:
        if self.cuda_graph is not None:
            self.cuda_graph.replay()
        elif self.compiled_fn is not None:
            self.compiled_fn()
        else:
            self.step_eager_static()

    def estimate_weight_and_kv_bytes(self) -> int:
        """Approximate BF16 bytes streamed from HBM per decode step (AR expert weights + KV cache)."""
        d_model = self.q_size
        qkv_dim = self.q_size + 2 * self.kv_size
        mlp0 = self.layers[0].mlp
        ffn_dim = 18944
        down_mod = getattr(mlp0, "down_proj", None)
        if down_mod is not None and hasattr(down_mod, "weight") and len(down_mod.weight.shape) == 2:
            ffn_dim = int(down_mod.weight.shape[1])
        und_weight_bytes = (
            self.num_layers * (qkv_dim * d_model + d_model * d_model + 2 * ffn_dim * d_model + d_model * ffn_dim)
            + self.vocab_size * d_model
        ) * 2
        kv_bytes = 2 * self.num_layers * self.batch_size * self.num_kv_heads * self.ctx_len * self.head_dim * 2
        return int(und_weight_bytes) + int(kv_bytes)

    def release(self) -> None:
        self.cuda_graph = None
        self.compiled_fn = None
        self.k_caches.clear()
        self.v_caches.clear()
        self.static_logits_out = None
        self.static_next_tokens_out = None
        self.cos_table = None
        self.sin_table = None


def _time_cuda_fn_ms(fn: Callable[[], None], device: Any, *, warmup: int, iters: int) -> dict[str, float]:
    import torch

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        samples: list[float] = []
        for _ in range(iters):
            ev0.record()
            fn()
            ev1.record()
            ev1.synchronize()
            samples.append(float(ev0.elapsed_time(ev1)))
    return {
        "p50_ms": round(_percentile(samples, 50.0), 3),
        "p95_ms": round(_percentile(samples, 95.0), 3),
        "p99_ms": round(_percentile(samples, 99.0), 3),
        "mean_ms": round(sum(samples) / float(max(1, len(samples))), 3),
    }


def _time_eager_interceptor_ms(
    pipeline: Any,
    *,
    batch_size: int,
    ctx_len: int,
    device: Any,
    warmup: int,
    iters: int,
    seed: int = 2026,
) -> dict[str, float]:
    """Measure exact MorphServe Eager Python dispatch (`BagelExecutionInterceptor.forward_ar_step_batch`)."""
    import torch
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache
    from morphserve.worker.bagel_interceptor import BagelExecutionInterceptor

    ic = BagelExecutionInterceptor(pipeline, batch_invariant_decode=False)
    ic.install()
    num_layers = len(pipeline.bagel.language_model.model.layers)
    first_attn = pipeline.bagel.language_model.model.layers[0].self_attn
    num_kv_heads = int(first_attn.num_kv_heads)
    head_dim = int(first_attn.head_dim)

    caches = []
    tok_list = []
    pos_list = []
    for bi in range(batch_size):
        c = NaiveCache(num_layers)
        for lidx in range(num_layers):
            rk, rv = _deterministic_row_kv(
                layer_idx=lidx,
                row_idx=bi,
                num_kv_heads=num_kv_heads,
                ctx_len=ctx_len,
                head_dim=head_dim,
                device=device,
                dtype=torch.bfloat16,
                seed=seed,
            )
            # `NaiveCache` stores `[seq_len, num_kv_heads, head_dim]`
            c.key_cache[lidx] = rk.permute(1, 0, 2).contiguous()
            c.value_cache[lidx] = rv.permute(1, 0, 2).contiguous()
        caches.append(c)
        tok_list.append(torch.tensor([1000 + 37 * bi], dtype=torch.long, device=device))
        pos_list.append(torch.tensor([ctx_len], dtype=torch.long, device=device))

    def _run_one() -> None:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ic.forward_ar_step_batch(tok_list, pos_list, caches, update_past_key_values=True, return_logits=False)
        # Roll back appended slot so every measured iter stays at exact `ctx_len`
        for c in caches:
            for lidx in range(num_layers):
                c.key_cache[lidx] = c.key_cache[lidx][:ctx_len]
                c.value_cache[lidx] = c.value_cache[lidx][:ctx_len]

    try:
        with torch.inference_mode():
            for _ in range(warmup):
                _run_one()
            torch.cuda.synchronize(device)
            samples: list[float] = []
            for _ in range(iters):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ic.forward_ar_step_batch(tok_list, pos_list, caches, update_past_key_values=True, return_logits=False)
                torch.cuda.synchronize(device)
                samples.append((time.perf_counter() - t0) * 1000.0)
                for c in caches:
                    for lidx in range(num_layers):
                        c.key_cache[lidx] = c.key_cache[lidx][:ctx_len]
                        c.value_cache[lidx] = c.value_cache[lidx][:ctx_len]
        return {
            "p50_ms": round(_percentile(samples, 50.0), 3),
            "p95_ms": round(_percentile(samples, 95.0), 3),
            "p99_ms": round(_percentile(samples, 99.0), 3),
            "mean_ms": round(sum(samples) / float(max(1, len(samples))), 3),
        }
    finally:
        ic.uninstall()
        caches.clear()
        del tok_list, pos_list
        gc.collect()
        torch.cuda.empty_cache()


# ==================== Zero-Intrusion DiT Layer Hook for Check (b) ====================


@contextmanager
def _hook_bagel_gen_layers(
    lm_model: Any,
    on_layer_complete: Callable[[int, int, Any], None],
    *,
    record_layer_events: bool = False,
):
    """Temporarily instrument `lm_model.forward` for `mode == 'gen'` without mutating repo files."""
    import torch

    orig_forward = lm_model.forward
    try:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import BaseNavitOutputWithPast

        def _make_out(seq: Any, pkv: Any) -> Any:
            return BaseNavitOutputWithPast(packed_query_sequence=seq, past_key_values=pkv)
    except ImportError:
        def _make_out(seq: Any, pkv: Any) -> Any:
            return type("NavitOut", (), {"packed_query_sequence": seq, "past_key_values": pkv})()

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
        if mode != "gen" or return_embeddings_only:
            return orig_forward(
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

        if packed_query_sequence is None:
            packed_query_sequence = lm_model.embed_tokens(packed_text_ids)
        pos_emb = None
        if hasattr(lm_model, "rotary_emb") and packed_query_position_ids is not None:
            cos, sin = lm_model.rotary_emb(packed_query_sequence, packed_query_position_ids.unsqueeze(0))
            pos_emb = (cos.squeeze(0), sin.squeeze(0))
        extra = (
            {
                "mode": "gen",
                "packed_vae_token_indexes": packed_vae_token_indexes,
                "packed_text_indexes": packed_text_indexes,
            }
            if getattr(lm_model, "use_moe", False)
            else {}
        )
        num_layers = len(lm_model.layers)
        for layer_idx, decoder_layer in enumerate(lm_model.layers):
            ev_pair = None
            if record_layer_events:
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
            on_layer_complete(layer_idx, num_layers, ev_pair)
        if hasattr(lm_model, "norm"):
            packed_query_sequence = lm_model.norm(
                packed_query_sequence, packed_text_indexes, packed_vae_token_indexes
            )
        return _make_out(packed_query_sequence, past_key_values)

    lm_model.forward = _wrapped_forward
    try:
        yield
    finally:
        lm_model.forward = orig_forward


def _run_dit_denoise_steps_with_latent(
    pipeline: Any,
    prep: dict[str, Any],
    device: Any,
    *,
    init_noise_override: Any | None = None,
) -> tuple[float, Any]:
    """Run BAGEL DiT denoising steps and return `(wall_ms, final_latent_cpu)`."""
    import torch

    gp = prep["gen_params"]
    gen_in = dict(prep["generation_input"])
    if init_noise_override is not None:
        gen_in["packed_init_noises"] = init_noise_override.clone()
    elif "packed_init_noises" in gen_in and hasattr(gen_in["packed_init_noises"], "clone"):
        gen_in["packed_init_noises"] = gen_in["packed_init_noises"].clone()

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        latents, *_ = pipeline.bagel.generate_image(
            past_key_values=prep["gen_context"]["past_key_values"],
            cfg_text_past_key_values=prep["cfg_text_context"]["past_key_values"],
            cfg_img_past_key_values=prep["cfg_img_context"]["past_key_values"],
            num_timesteps=gp.num_timesteps,
            timestep_shift=gp.timestep_shift,
            cfg_text_scale=gp.cfg_text_scale,
            cfg_img_scale=gp.cfg_img_scale,
            cfg_interval=gp.cfg_interval,
            cfg_renorm_min=gp.cfg_renorm_min,
            cfg_renorm_type=gp.cfg_renorm_type,
            **gen_in,
            cfg_text_packed_position_ids=prep["cfg_text_packed_position_ids"],
            cfg_img_packed_position_ids=prep["cfg_img_packed_position_ids"],
            return_trajectory_latents=False,
            scheduler=pipeline.scheduler,
            scheduler_kwargs=pipeline.scheduler_kwargs,
        )
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    lat0 = latents[0] if isinstance(latents, (list, tuple)) else latents
    return wall_ms, lat0.detach().cpu().clone()


def _run_dit_denoise_steps(pipeline: Any, prep: dict[str, Any], device: Any) -> float:
    wall_ms, _ = _run_dit_denoise_steps_with_latent(pipeline, prep, device)
    return wall_ms


def _decode_latent_to_pil(pipeline: Any, lat_cpu: Any, image_shape: Any, device: Any) -> Any:
    """Decode one CPU latent tensor through BAGEL's FLUX VAE while keeping VRAM peak minimal."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    lat_gpu = lat_cpu.to(device=device)
    try:
        with torch.inference_mode():
            out = pipeline._build_image_output(lat_gpu, image_shape)
        img = out.output["payload"]["image"]
        return img.convert("RGB")
    finally:
        del lat_gpu
        gc.collect()
        torch.cuda.empty_cache()


def _compare_latent_and_image_exactness(
    lat_ref_cpu: Any,
    lat_cand_cpu: Any,
    img_ref_pil: Any | None = None,
    img_cand_pil: Any | None = None,
) -> dict[str, Any]:
    """Compute exact latent + decoded RGB PIL image parity metrics (SHA256, max_abs_diff, SSIM)."""
    import torch
    from morphserve.bench.exactness import compute_ssim_rgb, pil_sha256, tensor_sha256

    diff = (lat_ref_cpu.float() - lat_cand_cpu.float()).abs()
    sha_lat_ref = tensor_sha256(lat_ref_cpu)
    sha_lat_cand = tensor_sha256(lat_cand_cpu)
    out: dict[str, Any] = {
        "latent_bit_exact": bool(torch.equal(lat_ref_cpu, lat_cand_cpu)),
        "latent_max_abs_diff": round(float(diff.max().item()), 8),
        "latent_mean_abs_diff": round(float(diff.mean().item()), 8),
        "latent_sha256_ref": sha_lat_ref,
        "latent_sha256_cand": sha_lat_cand,
        "latent_sha256_match": bool(sha_lat_ref == sha_lat_cand),
    }
    if img_ref_pil is not None and img_cand_pil is not None:
        sha_img_ref = pil_sha256(img_ref_pil)
        sha_img_cand = pil_sha256(img_cand_pil)
        rgb_m = compute_ssim_rgb(img_ref_pil, img_cand_pil)
        out.update(
            {
                "image_sha256_ref": sha_img_ref,
                "image_sha256_cand": sha_img_cand,
                "image_sha256_match": bool(sha_img_ref == sha_img_cand),
                "rgb_max_abs_diff_u8": int(rgb_m["max_abs_diff_u8"]),
                "rgb_mae_u8": float(rgb_m["mae_u8"]),
                "psnr_db": float(rgb_m["psnr_db"]),
                "ssim": float(rgb_m["ssim"]),
            }
        )
    return out


def _run_check_d_cfg_branch_for_resolution(
    pipeline: Any,
    ar_b1_runner: _StaticKvBagelArRunner,
    ar_b2_runner: _StaticKvBagelArRunner | None,
    *,
    resolution: int,
    dit_steps: int,
    ar_tokens_per_req: int,
    t0_cg_b1_ms: float,
    t0_cg_b2_ms: float,
    interactive_sla_ms: float,
    guard_ms: float,
    device: Any,
    decode_vae_exactness: bool = True,
    seed: int = 52,
) -> dict[str, Any]:
    """Check (d): Isolated per-CFG-branch / sub-layer timing, live 1-AR & 2-AR anti-phase CG preemption,
    DiT step overhead vs stock 3-way CFG, and B=1 image SHA256/max_abs_diff/SSIM exactness."""
    import torch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from morphserve.bench.harness import bagel_prepare_text_ctx
    from morphserve.bench.cg_preempt_probe_driver import (
        CgPreemptionDriver,
        QuantumBoundaryInfo,
        evaluate_cfg_branch_feasibility_matrix,
        hook_bagel_cfg_branch_preemption,
        summarize_samples_ms,
    )

    eff_steps = max(2, int(dit_steps))
    num_denoise_steps = max(1, eff_steps - 1)
    d_2x_cg_ms = 2.0 * float(t0_cg_b1_ms)
    res_out: dict[str, Any] = {
        "resolution": f"{resolution}x{resolution}",
        "height": int(resolution),
        "width": int(resolution),
        "dit_steps_param": eff_steps,
        "num_denoise_steps": num_denoise_steps,
        "ar_tokens_per_req": int(ar_tokens_per_req),
        "t0_cg_b1_ms": round(float(t0_cg_b1_ms), 3),
        "t0_cg_b2_ms": round(float(t0_cg_b2_ms), 3),
        "d_2x_cg_ms": round(d_2x_cg_ms, 3),
        "interactive_sla_ms": round(float(interactive_sla_ms), 3),
        "guard_ms": round(float(guard_ms), 3),
    }

    try:
        prompt = "A serene wooden cabin beside an alpine lake at golden hour, realistic photography."
        lm_model = pipeline.bagel.language_model.model
        num_layers = len(lm_model.layers)
        main_ctx = bagel_prepare_text_ctx(pipeline, prompt)
        cfg_img_ctx = bagel_prepare_text_ctx(pipeline, prompt)
        cfg_txt_ctx = bagel_prepare_text_ctx(pipeline, "")

        def _make_prep(steps_n: int) -> dict[str, Any]:
            sampling = OmniDiffusionSamplingParams(
                height=int(resolution),
                width=int(resolution),
                num_inference_steps=max(2, int(steps_n)),
                seed=int(seed),
                extra_args={
                    "cfg_text_scale": 4.0,
                    "cfg_img_scale": 1.5,
                    # Force full 3-way CFG on every step so worst-case quantum is measured cleanly.
                    "cfg_interval": [0.0, 1.0],
                    "cfg_renorm_type": "global",
                    "cfg_renorm_min": 0.0,
                    "timestep_shift": 3.0,
                },
            )
            sampling.past_key_values = main_ctx["past_key_values"]
            sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [int(resolution), int(resolution)]}
            sampling.cfg_text_past_key_values = cfg_txt_ctx["past_key_values"]
            sampling.cfg_text_kv_metadata = {"ropes": cfg_txt_ctx["ropes"], "image_shape": [int(resolution), int(resolution)]}
            sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
            sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [int(resolution), int(resolution)]}
            with torch.inference_mode():
                return pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)

        # Warmup BOTH 3-way batched and 1-way per-branch shapes so cuBLAS/FA2 kernels are cached
        prep_warm = _make_prep(2)
        _ = _run_dit_denoise_steps(pipeline, prep_warm, device)
        with hook_bagel_cfg_branch_preemption(lm_model, None, granularity="cfg_branch"):
            _ = _run_dit_denoise_steps(pipeline, prep_warm, device)
        del prep_warm
        gc.collect()
        torch.cuda.empty_cache()

        prep_canon = _make_prep(eff_steps)
        init_noise_ref = prep_canon["generation_input"]["packed_init_noises"].detach().clone()
        image_shape = prep_canon["image_shape"]

        # ---------- D1. Isolated Quantum Profiling (Stock 3-Way vs Per-CFG-Branch vs Sub-Layer) ----------
        stock_events: list[tuple[Any, Any]] = []

        def _on_stock_q(info: QuantumBoundaryInfo) -> None:
            if info.cuda_events is not None:
                stock_events.append(info.cuda_events)

        with hook_bagel_cfg_branch_preemption(
            lm_model, _on_stock_q, granularity="grouped_layer", record_quantum_events=True
        ):
            stock_solo_wall_ms, lat_stock_cpu = _run_dit_denoise_steps_with_latent(
                pipeline, prep_canon, device, init_noise_override=init_noise_ref
            )
        stock_layer_ms = [float(e0.elapsed_time(e1)) for e0, e1 in stock_events]
        stock_events.clear()
        stock_layer_stats = summarize_samples_ms(stock_layer_ms)

        branch_events: list[tuple[str, Any, Any]] = []

        def _on_branch_q(info: QuantumBoundaryInfo) -> None:
            if info.cuda_events is not None:
                branch_events.append((info.branch_name, info.cuda_events[0], info.cuda_events[1]))

        with hook_bagel_cfg_branch_preemption(
            lm_model, _on_branch_q, granularity="cfg_branch", record_quantum_events=True
        ):
            branch_solo_wall_ms, lat_branch_solo_cpu = _run_dit_denoise_steps_with_latent(
                pipeline, prep_canon, device, init_noise_override=init_noise_ref
            )
        branch_all_ms: list[float] = []
        branch_by_name: dict[str, list[float]] = {}
        for bname, e0, e1 in branch_events:
            dt = float(e0.elapsed_time(e1))
            branch_all_ms.append(dt)
            branch_by_name.setdefault(bname, []).append(dt)
        branch_events.clear()
        branch_stats = summarize_samples_ms(branch_all_ms)

        sublayer_events: list[tuple[str, Any, Any]] = []

        def _on_sublayer_q(info: QuantumBoundaryInfo) -> None:
            if info.cuda_events is not None:
                sublayer_events.append((info.sub_block, info.cuda_events[0], info.cuda_events[1]))

        with hook_bagel_cfg_branch_preemption(
            lm_model, _on_sublayer_q, granularity="cfg_branch_sublayer", record_quantum_events=True
        ):
            sublayer_solo_wall_ms, lat_sublayer_solo_cpu = _run_dit_denoise_steps_with_latent(
                pipeline, prep_canon, device, init_noise_override=init_noise_ref
            )
        attn_ms_list = [float(e0.elapsed_time(e1)) for sb, e0, e1 in sublayer_events if sb == "attn"]
        mlp_ms_list = [float(e0.elapsed_time(e1)) for sb, e0, e1 in sublayer_events if sb == "mlp"]
        sublayer_events.clear()
        attn_stats = summarize_samples_ms(attn_ms_list)
        mlp_stats = summarize_samples_ms(mlp_ms_list)
        max_sublayer_p50 = max(float(attn_stats["p50_ms"]), float(mlp_stats["p50_ms"]))
        max_sublayer_p95 = max(float(attn_stats["p95_ms"]), float(mlp_stats["p95_ms"]))

        unbatch_oh_ms = branch_solo_wall_ms - stock_solo_wall_ms
        unbatch_oh_pct = 100.0 * unbatch_oh_ms / max(1e-6, stock_solo_wall_ms)
        sublayer_oh_ms = sublayer_solo_wall_ms - stock_solo_wall_ms
        sublayer_oh_pct = 100.0 * sublayer_oh_ms / max(1e-6, stock_solo_wall_ms)

        res_out["isolated_quantum_profile"] = {
            "stock_3way_grouped_layer": {
                **stock_layer_stats,
                "solo_wall_ms": round(stock_solo_wall_ms, 2),
                "step_mean_ms": round(stock_solo_wall_ms / float(num_denoise_steps), 2),
            },
            "cfg_branch_layer": {
                **branch_stats,
                "solo_wall_ms": round(branch_solo_wall_ms, 2),
                "step_mean_ms": round(branch_solo_wall_ms / float(num_denoise_steps), 2),
                "unbatching_overhead_ms": round(unbatch_oh_ms, 2),
                "unbatching_overhead_pct": round(unbatch_oh_pct, 2),
                "quantum_reduction_vs_grouped_x": round(
                    float(stock_layer_stats["p50_ms"]) / max(1e-6, float(branch_stats["p50_ms"])), 3
                ),
                "by_branch": {k: summarize_samples_ms(v) for k, v in branch_by_name.items()},
            },
            "cfg_branch_sublayer": {
                "attn": attn_stats,
                "mlp": mlp_stats,
                "max_sublayer_p50_ms": round(max_sublayer_p50, 3),
                "max_sublayer_p95_ms": round(max_sublayer_p95, 3),
                "solo_wall_ms": round(sublayer_solo_wall_ms, 2),
                "step_mean_ms": round(sublayer_solo_wall_ms / float(num_denoise_steps), 2),
                "overhead_vs_stock_ms": round(sublayer_oh_ms, 2),
                "overhead_vs_stock_pct": round(sublayer_oh_pct, 2),
                "quantum_reduction_vs_grouped_x": round(
                    float(stock_layer_stats["p50_ms"]) / max(1e-6, max_sublayer_p50), 3
                ),
            },
        }

        # ---------- D2. Analytical Eq. (1)/(3)/(4) Feasibility Matrix ----------
        res_out["analytical_eq1_feasibility"] = evaluate_cfg_branch_feasibility_matrix(
            t0_cg_b1_ms=t0_cg_b1_ms,
            t0_cg_b2_ms=t0_cg_b2_ms,
            t_grouped_layer_ms=float(stock_layer_stats["p50_ms"]),
            t_cfg_branch_ms=float(branch_stats["p50_ms"]),
            t_sublayer_max_ms=max_sublayer_p50,
            interactive_sla_ms=interactive_sla_ms,
            guard_ms=guard_ms,
            num_layers=num_layers,
            num_branches=3,
        )

        # ---------- D3. Live 1-AR and 2-AR (Anti-Phase) Mid-DiT Preemption Under CUDA Graph AR ----------
        policy_specs: list[tuple[str, str, str, float, dict[str, float], float]] = [
            (
                "step_level_1tok",
                "step",
                "step_1tok",
                d_2x_cg_ms,
                {"grouped_layer": float(stock_layer_stats["p50_ms"])},
                stock_solo_wall_ms,
            ),
            (
                "step_level_wt",
                "step",
                "step_wt",
                d_2x_cg_ms,
                {"grouped_layer": float(stock_layer_stats["p50_ms"])},
                stock_solo_wall_ms,
            ),
            (
                "per_layer_grouped_d50ms",
                "grouped_layer",
                "edf",
                float(interactive_sla_ms),
                {"grouped_layer": float(stock_layer_stats["p50_ms"])},
                stock_solo_wall_ms,
            ),
            (
                "per_layer_grouped_2x_cg",
                "grouped_layer",
                "edf",
                d_2x_cg_ms,
                {"grouped_layer": float(stock_layer_stats["p50_ms"])},
                stock_solo_wall_ms,
            ),
            (
                "cfg_branch_d50ms",
                "cfg_branch",
                "edf",
                float(interactive_sla_ms),
                {"branch_layer": float(branch_stats["p50_ms"])},
                branch_solo_wall_ms,
            ),
            (
                "cfg_branch_2x_cg",
                "cfg_branch",
                "edf",
                d_2x_cg_ms,
                {"branch_layer": float(branch_stats["p50_ms"])},
                branch_solo_wall_ms,
            ),
            (
                "cfg_branch_sublayer_2x_cg",
                "cfg_branch_sublayer",
                "edf",
                d_2x_cg_ms,
                {
                    "attn": float(attn_stats["p50_ms"]),
                    "mlp": float(mlp_stats["p50_ms"]),
                },
                sublayer_solo_wall_ms,
            ),
        ]

        lat_branch_preempt_cpu: Any = None
        lat_sublayer_preempt_cpu: Any = None
        lat_grouped_preempt_cpu: Any = None

        for scenario_key, scen_name in (
            ("live_preemption_1ar", "1ar"),
            ("live_preemption_2ar_antiphase", "2ar_antiphase"),
        ):
            scen_rows: dict[str, Any] = {}
            for pol_name, gran, s_mode, tgt_slo, q_map, own_solo_ms in policy_specs:
                driver = CgPreemptionDriver(
                    policy_name=pol_name,
                    granularity=gran,
                    step_mode=s_mode,
                    ar_b1_runner=ar_b1_runner,
                    ar_b2_runner=ar_b2_runner,
                    device=device,
                    target_slo_ms=tgt_slo,
                    d_2x_cg_ms=d_2x_cg_ms,
                    interactive_sla_ms=interactive_sla_ms,
                    guard_ms=guard_ms,
                    quantum_est_ms=q_map,
                    t_ar_b1_ms=t0_cg_b1_ms,
                    t_ar_b2_ms=t0_cg_b2_ms,
                    scenario=scen_name,
                    ar_tokens_per_req=ar_tokens_per_req,
                    num_denoise_steps=num_denoise_steps,
                    max_waves=2,
                    first_arrival_offset_ms=45.0,
                    antiphase_offset_ms=3.5 * tgt_slo,
                    wave_gap_ms=40.0,
                    enable_coalescing=(scen_name == "2ar_antiphase" and ar_b2_runner is not None),
                )
                driver.begin_run()
                with hook_bagel_cfg_branch_preemption(
                    lm_model,
                    driver.on_quantum_complete,
                    granularity=gran,
                    record_quantum_events=False,
                    on_step_complete=driver.on_step_complete,
                ):
                    _, lat_run_cpu = _run_dit_denoise_steps_with_latent(
                        pipeline, prep_canon, device, init_noise_override=init_noise_ref
                    )
                # For step_level_1tok, do not pollute wall-clock with post-DiT drain; drain only mid-DiT tasks for others
                driver.end_dit_and_drain(drain_remaining=(s_mode != "step_1tok"))
                row = driver.summarize(
                    reference_solo_wall_ms=own_solo_ms,
                    stock_solo_wall_ms=stock_solo_wall_ms,
                )
                # Record latent exactness directly per run
                ref_lat_for_pol = (
                    lat_branch_solo_cpu
                    if gran in ("cfg_branch", "cfg_branch_sublayer")
                    else lat_stock_cpu
                )
                row["dit_latent_bit_exact_vs_own_solo"] = bool(torch.equal(lat_run_cpu, ref_lat_for_pol))
                scen_rows[pol_name] = row

                if scen_name == "1ar":
                    if pol_name == "cfg_branch_2x_cg":
                        lat_branch_preempt_cpu = lat_run_cpu
                    elif pol_name == "cfg_branch_sublayer_2x_cg":
                        lat_sublayer_preempt_cpu = lat_run_cpu
                    elif pol_name == "per_layer_grouped_2x_cg":
                        lat_grouped_preempt_cpu = lat_run_cpu
                del lat_run_cpu, driver

            res_out[scenario_key] = scen_rows

        # ---------- D4. B=1 Image Bit-Exactness (SHA256 / max_abs_diff / SSIM) ----------
        img_stock_pil = None
        img_branch_solo_pil = None
        img_sublayer_solo_pil = None
        img_branch_preempt_pil = None
        img_sublayer_preempt_pil = None
        img_grouped_preempt_pil = None

        if decode_vae_exactness:
            img_stock_pil = _decode_latent_to_pil(pipeline, lat_stock_cpu, image_shape, device)
            img_branch_solo_pil = _decode_latent_to_pil(pipeline, lat_branch_solo_cpu, image_shape, device)
            img_sublayer_solo_pil = _decode_latent_to_pil(pipeline, lat_sublayer_solo_cpu, image_shape, device)
            if lat_branch_preempt_cpu is not None:
                img_branch_preempt_pil = _decode_latent_to_pil(pipeline, lat_branch_preempt_cpu, image_shape, device)
            if lat_sublayer_preempt_cpu is not None:
                img_sublayer_preempt_pil = _decode_latent_to_pil(pipeline, lat_sublayer_preempt_cpu, image_shape, device)
            if lat_grouped_preempt_cpu is not None:
                img_grouped_preempt_pil = _decode_latent_to_pil(pipeline, lat_grouped_preempt_cpu, image_shape, device)

        exactness_out: dict[str, Any] = {
            "vae_decoded": bool(decode_vae_exactness),
            "cfg_branch_solo_vs_stock_3way_cfg": _compare_latent_and_image_exactness(
                lat_stock_cpu, lat_branch_solo_cpu, img_stock_pil, img_branch_solo_pil
            ),
            "cfg_branch_sublayer_solo_vs_cfg_branch_solo": _compare_latent_and_image_exactness(
                lat_branch_solo_cpu, lat_sublayer_solo_cpu, img_branch_solo_pil, img_sublayer_solo_pil
            ),
        }
        if lat_branch_preempt_cpu is not None:
            exactness_out["cfg_branch_preempt_vs_cfg_branch_solo"] = _compare_latent_and_image_exactness(
                lat_branch_solo_cpu, lat_branch_preempt_cpu, img_branch_solo_pil, img_branch_preempt_pil
            )
            exactness_out["cfg_branch_preempt_vs_stock_3way_cfg"] = _compare_latent_and_image_exactness(
                lat_stock_cpu, lat_branch_preempt_cpu, img_stock_pil, img_branch_preempt_pil
            )
        if lat_sublayer_preempt_cpu is not None:
            exactness_out["cfg_branch_sublayer_preempt_vs_cfg_branch_solo"] = _compare_latent_and_image_exactness(
                lat_branch_solo_cpu, lat_sublayer_preempt_cpu, img_branch_solo_pil, img_sublayer_preempt_pil
            )
            exactness_out["cfg_branch_sublayer_preempt_vs_stock_3way_cfg"] = _compare_latent_and_image_exactness(
                lat_stock_cpu, lat_sublayer_preempt_cpu, img_stock_pil, img_sublayer_preempt_pil
            )
        if lat_grouped_preempt_cpu is not None:
            exactness_out["grouped_preempt_vs_stock_3way_cfg"] = _compare_latent_and_image_exactness(
                lat_stock_cpu, lat_grouped_preempt_cpu, img_stock_pil, img_grouped_preempt_pil
            )

        res_out["b1_image_exactness"] = exactness_out
        res_out["status"] = "ok"
    except BaseException as exc:
        res_out["status"] = "error"
        res_out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res_out


def _run_check_b_for_resolution(
    pipeline: Any,
    ar_b1_runner: _StaticKvBagelArRunner,
    *,
    resolution: int,
    dit_steps: int,
    t0_cudagraph_ms: float,
    interactive_sla_ms: float,
    guard_ms: float,
    device: Any,
) -> dict[str, Any]:
    """Measure solo DiT `t_lay`, Eq. (3) feasibility, and real M4 CUDA-Graph interleaving at `resolution`."""
    import torch
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from morphserve.bench.harness import bagel_prepare_text_ctx

    res_out: dict[str, Any] = {
        "resolution": f"{resolution}x{resolution}",
        "height": int(resolution),
        "width": int(resolution),
        "dit_steps": int(dit_steps),
    }

    try:
        prompt = "A serene wooden cabin beside an alpine lake at golden hour, realistic photography."
        num_layers = len(pipeline.bagel.language_model.model.layers)
        main_ctx = bagel_prepare_text_ctx(pipeline, prompt)
        cfg_img_ctx = bagel_prepare_text_ctx(pipeline, prompt)
        cfg_txt_ctx = bagel_prepare_text_ctx(pipeline, "")

        def _make_prep(steps_n: int) -> dict[str, Any]:
            sampling = OmniDiffusionSamplingParams(
                height=resolution,
                width=resolution,
                num_inference_steps=steps_n,
                seed=52,
                extra_args={
                    "cfg_text_scale": 4.0,
                    "cfg_img_scale": 1.5,
                    # Force full 3-branch CFG on every measured step (worst-case layer duration `t_lay`)
                    "cfg_interval": [0.0, 1.0],
                    "cfg_renorm_type": "global",
                    "cfg_renorm_min": 0.0,
                    "timestep_shift": 3.0,
                },
            )
            sampling.past_key_values = main_ctx["past_key_values"]
            sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [resolution, resolution]}
            sampling.cfg_text_past_key_values = cfg_txt_ctx["past_key_values"]
            sampling.cfg_text_kv_metadata = {"ropes": cfg_txt_ctx["ropes"], "image_shape": [resolution, resolution]}
            sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
            sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [resolution, resolution]}
            with torch.inference_mode():
                return pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)

        # Warmup 2 steps (BAGEL requires num_inference_steps >= 2) so FlashAttention / cuBLAS shapes are cached
        prep_warm = _make_prep(2)
        _ = _run_dit_denoise_steps(pipeline, prep_warm, device)
        del prep_warm
        gc.collect()

        # Pass 1: Solo DiT layer profile (zero per-layer CPU sync; resolve CUDA events after step)
        prep_solo = _make_prep(dit_steps)
        recorded_event_pairs: list[tuple[Any, Any]] = []

        def _on_solo_layer(lidx: int, n_l: int, ev_pair: Any) -> None:
            if ev_pair is not None:
                recorded_event_pairs.append(ev_pair)

        with _hook_bagel_gen_layers(
            pipeline.bagel.language_model.model, _on_solo_layer, record_layer_events=True
        ):
            solo_wall_ms = _run_dit_denoise_steps(pipeline, prep_solo, device)
        del prep_solo

        solo_layer_ms_list = [float(e0.elapsed_time(e1)) for e0, e1 in recorded_event_pairs]
        recorded_event_pairs.clear()
        t_lay_p50_ms = _percentile(solo_layer_ms_list, 50.0)
        t_lay_p95_ms = _percentile(solo_layer_ms_list, 95.0)
        t_step_28l_ms = t_lay_p50_ms * float(num_layers)
        res_out["solo_dit"] = {
            "num_layer_samples": len(solo_layer_ms_list),
            "dit_layer_p50_ms": round(t_lay_p50_ms, 3),
            "dit_layer_p95_ms": round(t_lay_p95_ms, 3),
            "dit_28layer_step_ms": round(t_step_28l_ms, 2),
            "solo_wall_ms": round(solo_wall_ms, 2),
        }

        # Analytical Eq. (3) feasibility for BOTH regimes
        eq3 = evaluate_dual_slo_regimes(
            t0_cudagraph_ms=t0_cudagraph_ms,
            t_lay_ms=t_lay_p50_ms,
            interactive_sla_ms=interactive_sla_ms,
            guard_ms=guard_ms,
            num_layers=num_layers,
        )
        res_out["eq3_feasibility"] = eq3

        # Pass 2: Real interleaved runs (step-level k=28, M4 D_ar=50ms, M4 D_ar=2*T_0)
        k_50 = int(eq3["interactive_sla_50ms"]["k_clamped"])
        k_2x = int(eq3["strict_2x_cudagraph_t0"]["k_clamped"])
        policies: list[tuple[str, int, float]] = [
            ("step_level_preemption", num_layers, interactive_sla_ms),
            ("m4_layer_chunk_d50ms", k_50, interactive_sla_ms),
            ("m4_layer_chunk_2x_t0", k_2x, 2.0 * float(t0_cudagraph_ms)),
        ]

        interleaved_out: dict[str, Any] = {}
        d_2x_ms = 2.0 * float(t0_cudagraph_ms)

        for pol_name, chunk_k, target_slo_ms in policies:
            prep_run = _make_prep(dit_steps)
            tok_timestamps_s: list[float] = []
            ar_gpu_ms_list: list[float] = []
            layers_since_ar = [0]
            ar_ev0 = torch.cuda.Event(enable_timing=True)
            ar_ev1 = torch.cuda.Event(enable_timing=True)

            # Anchor initial token timestamp right before first DiT layer executes
            torch.cuda.synchronize(device)
            ar_b1_runner.replay()
            torch.cuda.synchronize(device)
            tok_timestamps_s.append(time.perf_counter())

            def _on_interleaved_layer(lidx: int, n_l: int, _ev_pair: Any) -> None:
                layers_since_ar[0] += 1
                if layers_since_ar[0] >= chunk_k or lidx == (n_l - 1):
                    layers_since_ar[0] = 0
                    ar_ev0.record()
                    ar_b1_runner.replay()
                    ar_ev1.record()
                    ar_ev1.synchronize()
                    tok_timestamps_s.append(time.perf_counter())
                    ar_gpu_ms_list.append(float(ar_ev0.elapsed_time(ar_ev1)))

            with _hook_bagel_gen_layers(pipeline.bagel.language_model.model, _on_interleaved_layer):
                wall_ms = _run_dit_denoise_steps(pipeline, prep_run, device)
            del prep_run

            tpots_ms = [
                (tok_timestamps_s[i] - tok_timestamps_s[i - 1]) * 1000.0
                for i in range(1, len(tok_timestamps_s))
            ]
            n_ar = len(ar_gpu_ms_list)
            expected_ideal_wall = solo_wall_ms + (float(n_ar) * float(t0_cudagraph_ms))
            sw_overhead_ms = wall_ms - expected_ideal_wall
            sw_overhead_pct = (sw_overhead_ms / max(1e-6, solo_wall_ms)) * 100.0
            att_50 = (100.0 * sum(1 for t in tpots_ms if t <= interactive_sla_ms) / max(1, len(tpots_ms)))
            att_2x = (100.0 * sum(1 for t in tpots_ms if t <= d_2x_ms) / max(1, len(tpots_ms)))
            att_target = (100.0 * sum(1 for t in tpots_ms if t <= target_slo_ms) / max(1, len(tpots_ms)))

            interleaved_out[pol_name] = {
                "yield_every_k_layers": int(chunk_k),
                "target_slo_ms": round(float(target_slo_ms), 3),
                "ar_steps_interleaved": int(n_ar),
                "tpot_p50_ms": round(_percentile(tpots_ms, 50.0), 3),
                "tpot_p95_ms": round(_percentile(tpots_ms, 95.0), 3),
                "tpot_p99_ms": round(_percentile(tpots_ms, 99.0), 3),
                "tpot_max_ms": round(max(tpots_ms) if tpots_ms else 0.0, 3),
                "ar_interleaved_gpu_p50_ms": round(_percentile(ar_gpu_ms_list, 50.0), 3),
                "slo_attainment_target_pct": round(att_target, 1),
                "slo_attainment_50ms_pct": round(att_50, 1),
                "slo_attainment_2x_t0_pct": round(att_2x, 1),
                "miss_ratio_vs_50ms_x": round((_percentile(tpots_ms, 50.0) / interactive_sla_ms), 3),
                "miss_ratio_vs_2x_t0_x": round((_percentile(tpots_ms, 50.0) / d_2x_ms), 3),
                "total_wall_ms": round(wall_ms, 2),
                "switching_overhead_ms": round(sw_overhead_ms, 2),
                "switching_overhead_pct": round(sw_overhead_pct, 2),
            }

        res_out["interleaved_policies"] = interleaved_out
        res_out["status"] = "ok"
    except BaseException as exc:
        res_out["status"] = "error"
        res_out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res_out


# ==================== Check (c) Layer-0 Pure GEMM Invariance Helper ====================


def _check_layer0_gemm_invariance(
    pipeline: Any,
    *,
    batch_sizes: Sequence[int],
    device: Any,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify Innovation-1 pure GEMM invariance (`B=1..max_b`) + cuBLAS delta on real BAGEL weights."""
    import torch
    from morphserve.kernels.batch_invariant_gemm import apply_batch_invariant_linear, apply_batch_invariant_mlp

    max_b = max(int(b) for b in batch_sizes)
    layer0 = pipeline.bagel.language_model.model.layers[0]
    lm_head = pipeline.bagel.language_model.lm_head
    d_model = int(layer0.self_attn.q_size)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + 77)
    x_full = torch.randn((max_b, d_model), generator=gen, dtype=torch.bfloat16, device=device) * 0.25

    def _run_proj_stack(x: Any, *, use_bi: bool) -> Any:
        qkv = _call_linear_maybe_tuple(layer0.self_attn.qkv_proj, x, use_batch_invariant=use_bi)
        o_out = _call_linear_maybe_tuple(layer0.self_attn.o_proj, qkv[:, :d_model], use_batch_invariant=use_bi)
        m_out = _call_mlp_maybe_bi(layer0.mlp, o_out, use_batch_invariant=use_bi)
        return _call_lm_head_maybe_bi(lm_head, m_out, use_batch_invariant=use_bi)

    with torch.inference_mode():
        bi_b1_rows = [_run_proj_stack(x_full[i : i + 1], use_bi=True) for i in range(max_b)]
        cb_b1_rows = [_run_proj_stack(x_full[i : i + 1], use_bi=False) for i in range(max_b)]

        bi_vs_cb_b1_diff = float((bi_b1_rows[0].float() - cb_b1_rows[0].float()).abs().max().item())
        per_b: dict[str, Any] = {}
        for b in batch_sizes:
            bi = int(b)
            yb_bi = _run_proj_stack(x_full[:bi], use_bi=True)
            yb_cb = _run_proj_stack(x_full[:bi], use_bi=False)
            ref_bi = torch.cat(bi_b1_rows[:bi], dim=0)
            ref_cb = torch.cat(cb_b1_rows[:bi], dim=0)
            per_b[f"B={bi}"] = {
                "triton_b1_max_abs_diff": float((yb_bi.float() - ref_bi.float()).abs().max().item()),
                "triton_b1_bit_exact": bool(torch.equal(yb_bi, ref_bi)),
                "cublas_b1_max_abs_diff": float((yb_cb.float() - ref_cb.float()).abs().max().item()),
                "cublas_b1_bit_exact": bool(torch.equal(yb_cb, ref_cb)),
                "triton_vs_cublas_max_abs_diff": round(float((yb_bi.float() - yb_cb.float()).abs().max().item()), 6),
            }
    return {
        "triton_vs_cublas_b1_max_abs_diff": round(bi_vs_cb_b1_diff, 6),
        "all_triton_bit_exact": all(v["triton_b1_bit_exact"] for v in per_b.values()),
        "by_batch_size": per_b,
    }


# ==================== Full Live 1xA100 Probe & Synthetic Mode ====================


def run_live_m4_cudagraph_probe(
    *,
    model_dir: Path,
    device_idx: int = 0,
    batch_sizes: Sequence[int] = (1, 2, 4, 8),
    ctx_len: int = DEFAULT_CTX_LEN,
    resolutions: Sequence[int] = (512, 1024),
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    guard_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
    warmup: int = 5,
    ar_iters: int = 25,
    eager_iters: int = 10,
    dit_steps_512: int = 3,
    dit_steps_1024: int = 2,
    run_batch_invariant: bool = True,
    enable_cfg_branch_preempt: bool = False,
    cfg_branch_only: bool = False,
    cfg_branch_dit_steps_512: int = 4,
    cfg_branch_dit_steps_1024: int = 3,
    cfg_branch_ar_tokens_512: int = 16,
    cfg_branch_ar_tokens_1024: int = 24,
    decode_vae_exactness: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute the full Branch 3 1xA100 probe on real `BAGEL-7B-MoT` weights (< 3 min)."""
    import torch
    from morphserve.bench.harness import destroy_dist_if_initialized
    from morphserve.kernels.batch_invariant_gemm import has_triton_cuda_backend
    from morphserve.models import load_bagel_pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run inside a 1xA100 container or pass --synthetic")

    t_all0 = time.perf_counter()
    device = torch.device(f"cuda:{int(device_idx)}")
    torch.cuda.set_device(device)
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))

    t_load0 = time.perf_counter()
    pipeline = load_bagel_pipeline(model_dir, device_index=int(device_idx))
    load_s = round(time.perf_counter() - t_load0, 2)

    eff_enable_cfg_branch = bool(enable_cfg_branch_preempt or cfg_branch_only)
    eff_batch_sizes = (
        [b for b in batch_sizes if int(b) in (1, 2)] or [1, 2]
        if cfg_branch_only
        else [int(b) for b in batch_sizes]
    )
    if eff_enable_cfg_branch:
        for req_b in (1, 2):
            if req_b not in eff_batch_sizes:
                eff_batch_sizes.append(req_b)
        eff_batch_sizes = sorted(set(eff_batch_sizes))
    eff_run_bi = bool(run_batch_invariant and not cfg_branch_only)

    report: dict[str, Any] = {
        "schema": "morphserve.branch3.m4_cudagraph_sensitivity.v1",
        "mode": "live_bagel_cuda",
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_sm_count": int(torch.cuda.get_device_properties(device).multi_processor_count),
        "torch_version": str(torch.__version__),
        "model_dir": str(model_dir),
        "load_seconds": load_s,
        "ctx_len": int(ctx_len),
        "batch_sizes": [int(b) for b in eff_batch_sizes],
        "resolutions": [int(r) for r in resolutions],
        "interactive_sla_ms": float(interactive_sla_ms),
        "guard_ms": float(guard_ms),
        "triton_cuda_backend": has_triton_cuda_backend(),
        "enable_cfg_branch_preempt": eff_enable_cfg_branch,
        "cfg_branch_only": bool(cfg_branch_only),
    }

    max_b = max(int(b) for b in eff_batch_sizes)
    ar_b1_keep_runner: _StaticKvBagelArRunner | None = None
    ar_b2_keep_runner: _StaticKvBagelArRunner | None = None

    try:
        # -------------------- (a) CUDA-Graphed vs Eager AR Decode Across B = 1, 2, 4, 8 --------------------
        check_a_rows: dict[str, Any] = {}
        stock_b1_logits_cpu: list[Any] = []
        stock_logits_by_b_cpu: dict[int, Any] = {}

        # Collect deterministic B=1 stock cuBLAS reference logits for rows 0..max_b-1 (only ~60 MB VRAM)
        if eff_run_bi:
            for ridx in range(max_b):
                r1 = _StaticKvBagelArRunner(
                    pipeline,
                    batch_size=1,
                    ctx_len=ctx_len,
                    device=device,
                    use_batch_invariant=False,
                    seed=seed,
                    row_indices=[ridx],
                )
                with torch.inference_mode():
                    r1.step_eager_static()
                torch.cuda.synchronize(device)
                stock_b1_logits_cpu.append(r1.static_logits_out.detach().cpu().clone())
                r1.release()
            gc.collect()
            torch.cuda.empty_cache()

        t0_cg_b1_ms = 0.0
        t0_cg_b2_ms = 0.0
        t0_eager_b1_ms = 0.0

        for b in eff_batch_sizes:
            bi = int(b)
            eager_ic = _time_eager_interceptor_ms(
                pipeline,
                batch_size=bi,
                ctx_len=ctx_len,
                device=device,
                warmup=min(3, warmup),
                iters=eager_iters,
                seed=seed,
            )

            runner = _StaticKvBagelArRunner(
                pipeline,
                batch_size=bi,
                ctx_len=ctx_len,
                device=device,
                use_batch_invariant=False,
                seed=seed,
            )
            eager_static = _time_cuda_fn_ms(
                runner.step_eager_static, device, warmup=min(3, warmup), iters=eager_iters
            )
            backend = runner.capture(warmup_iters=max(3, min(5, warmup)))
            cg_timing = _time_cuda_fn_ms(runner.replay, device, warmup=warmup, iters=ar_iters)

            if eff_run_bi:
                # Re-run once from fresh KV seed for clean exactness comparison
                runner_ex = _StaticKvBagelArRunner(
                    pipeline,
                    batch_size=bi,
                    ctx_len=ctx_len,
                    device=device,
                    use_batch_invariant=False,
                    seed=seed,
                )
                with torch.inference_mode():
                    runner_ex.step_eager_static()
                torch.cuda.synchronize(device)
                stock_logits_by_b_cpu[bi] = runner_ex.static_logits_out.detach().cpu().clone()
                runner_ex.release()

            cg_p50 = float(cg_timing["p50_ms"])
            eg_p50 = float(eager_ic["p50_ms"])
            if bi == 1:
                t0_cg_b1_ms = cg_p50
                t0_eager_b1_ms = eg_p50
            elif bi == 2:
                t0_cg_b2_ms = cg_p50

            est_bytes = runner.estimate_weight_and_kv_bytes()
            eff_bw_gbps = (float(est_bytes) / max(1e-9, cg_p50 * 1e-3)) / 1e9

            check_a_rows[f"B={bi}"] = {
                "batch_size": bi,
                "capture_backend": backend,
                "cuda_graph_capture_error": runner.capture_error,
                "torch_compile_error": runner.compile_error,
                "eager_interceptor_p50_ms": eg_p50,
                "eager_interceptor_p95_ms": eager_ic["p95_ms"],
                "eager_static_kv_p50_ms": eager_static["p50_ms"],
                "cudagraph_p50_ms": cg_p50,
                "cudagraph_p95_ms": cg_timing["p95_ms"],
                "cudagraph_p99_ms": cg_timing["p99_ms"],
                "python_dispatch_tax_ms": round(eg_p50 - cg_p50, 3),
                "cudagraph_speedup_vs_eager_x": round(eg_p50 / max(1e-6, cg_p50), 3),
                "eager_aggregate_tok_per_s": round((bi * 1000.0) / max(1e-6, eg_p50), 2),
                "cudagraph_aggregate_tok_per_s": round((bi * 1000.0) / max(1e-6, cg_p50), 2),
                "est_hbm_bytes_per_step": est_bytes,
                "effective_hbm_bandwidth_gbps": round(eff_bw_gbps, 1),
            }

            if bi == 1:
                ar_b1_keep_runner = runner
            elif bi == 2 and eff_enable_cfg_branch:
                ar_b2_keep_runner = runner
            else:
                runner.release()
                gc.collect()
                torch.cuda.empty_cache()

        # Backfill microbatching speedup vs B=1 once B=1 is known
        b1_cg = t0_cg_b1_ms if t0_cg_b1_ms > 0.0 else float(next(iter(check_a_rows.values()))["cudagraph_p50_ms"])
        b2_cg = t0_cg_b2_ms if t0_cg_b2_ms > 0.0 else b1_cg
        b1_eg = t0_eager_b1_ms if t0_eager_b1_ms > 0.0 else float(next(iter(check_a_rows.values()))["eager_interceptor_p50_ms"])
        for row in check_a_rows.values():
            bi = int(row["batch_size"])
            row["cudagraph_microbatch_speedup_vs_b1_x"] = round(
                (float(bi) * b1_cg) / max(1e-6, float(row["cudagraph_p50_ms"])), 3
            )
            row["eager_microbatch_speedup_vs_b1_x"] = round(
                (float(bi) * b1_eg) / max(1e-6, float(row["eager_interceptor_p50_ms"])), 3
            )

        report["check_a_ar_decode_cudagraph_vs_eager"] = {
            "t0_cudagraph_b1_ms": round(b1_cg, 3),
            "t0_cudagraph_b2_ms": round(b2_cg, 3),
            "t0_eager_b1_ms": round(b1_eg, 3),
            "b1_python_dispatch_tax_ms": round(b1_eg - b1_cg, 3),
            "by_batch_size": check_a_rows,
        }

        # -------------------- (c) Batch-Invariant Triton GEMM Overhead & Exactness --------------------
        if eff_run_bi and has_triton_cuda_backend():
            bi_b1_logits_cpu: list[Any] = []
            for ridx in range(max_b):
                r1 = _StaticKvBagelArRunner(
                    pipeline,
                    batch_size=1,
                    ctx_len=ctx_len,
                    device=device,
                    use_batch_invariant=True,
                    seed=seed,
                    row_indices=[ridx],
                )
                with torch.inference_mode():
                    r1.step_eager_static()
                torch.cuda.synchronize(device)
                bi_b1_logits_cpu.append(r1.static_logits_out.detach().cpu().clone())
                r1.release()
            gc.collect()
            torch.cuda.empty_cache()

            check_c_rows: dict[str, Any] = {}
            for b in eff_batch_sizes:
                bi = int(b)
                runner_bi = _StaticKvBagelArRunner(
                    pipeline,
                    batch_size=bi,
                    ctx_len=ctx_len,
                    device=device,
                    use_batch_invariant=True,
                    seed=seed,
                )
                # Fresh 1-step exactness snapshot BEFORE timing loop mutates slot
                with torch.inference_mode():
                    runner_bi.step_eager_static()
                torch.cuda.synchronize(device)
                bi_logits_cpu = runner_bi.static_logits_out.detach().cpu().clone()

                bi_backend = runner_bi.capture(warmup_iters=max(3, min(5, warmup)))
                bi_timing = _time_cuda_fn_ms(runner_bi.replay, device, warmup=warmup, iters=ar_iters)
                runner_bi.release()
                gc.collect()
                torch.cuda.empty_cache()

                stock_cg_ms = float(check_a_rows[f"B={bi}"]["cudagraph_p50_ms"])
                bi_cg_ms = float(bi_timing["p50_ms"])
                delta_ms = bi_cg_ms - stock_cg_ms
                overhead_pct = ((bi_cg_ms / max(1e-6, stock_cg_ms)) - 1.0) * 100.0

                ref_bi = torch.cat(bi_b1_logits_cpu[:bi], dim=0)
                ref_stock = torch.cat(stock_b1_logits_cpu[:bi], dim=0)
                stock_b_logits = stock_logits_by_b_cpu[bi]

                triton_self_max_diff = float((bi_logits_cpu.float() - ref_bi.float()).abs().max().item())
                triton_self_exact = bool(torch.equal(bi_logits_cpu, ref_bi))
                triton_argmax_match = float(
                    (torch.argmax(bi_logits_cpu, dim=-1) == torch.argmax(ref_bi, dim=-1)).float().mean().item() * 100.0
                )

                cublas_drift_max_diff = float((stock_b_logits.float() - ref_stock.float()).abs().max().item())
                cublas_drift_exact = bool(torch.equal(stock_b_logits, ref_stock))
                cublas_argmax_match = float(
                    (torch.argmax(stock_b_logits, dim=-1) == torch.argmax(ref_stock, dim=-1)).float().mean().item() * 100.0
                )

                vs_cublas_max_diff = float((bi_logits_cpu.float() - stock_b_logits.float()).abs().max().item())
                vs_cublas_mean_diff = float((bi_logits_cpu.float() - stock_b_logits.float()).abs().mean().item())
                vs_cublas_argmax_match = float(
                    (torch.argmax(bi_logits_cpu, dim=-1) == torch.argmax(stock_b_logits, dim=-1)).float().mean().item() * 100.0
                )

                check_c_rows[f"B={bi}"] = {
                    "batch_size": bi,
                    "capture_backend": bi_backend,
                    "cuda_graph_capture_error": runner_bi.capture_error,
                    "stock_cudagraph_p50_ms": stock_cg_ms,
                    "batch_invariant_cudagraph_p50_ms": bi_cg_ms,
                    "batch_invariant_cudagraph_p95_ms": bi_timing["p95_ms"],
                    "overhead_delta_ms": round(delta_ms, 3),
                    "overhead_pct": round(overhead_pct, 2),
                    # Self-consistency (B=1 vs B=N under batch_invariant)
                    "triton_self_consistent_max_abs_diff": round(triton_self_max_diff, 6),
                    "triton_self_consistent_bit_exact": triton_self_exact,
                    "triton_self_consistent_argmax_match_pct": round(triton_argmax_match, 2),
                    # Stock cuBLAS drift (B=1 vs B=N)
                    "cublas_b1_drift_max_abs_diff": round(cublas_drift_max_diff, 6),
                    "cublas_b1_drift_bit_exact": cublas_drift_exact,
                    "cublas_b1_drift_argmax_match_pct": round(cublas_argmax_match, 2),
                    # Transparent delta vs stock cuBLAS at same B
                    "triton_vs_cublas_max_abs_diff": round(vs_cublas_max_diff, 6),
                    "triton_vs_cublas_mean_abs_diff": round(vs_cublas_mean_diff, 6),
                    "triton_vs_cublas_argmax_match_pct": round(vs_cublas_argmax_match, 2),
                }

            b1_vs_cb = float((bi_b1_logits_cpu[0].float() - stock_b1_logits_cpu[0].float()).abs().max().item())
            b1_vs_cb_argmax = bool(
                int(torch.argmax(bi_b1_logits_cpu[0], dim=-1).item())
                == int(torch.argmax(stock_b1_logits_cpu[0], dim=-1).item())
            )
            layer0_gemm_check = _check_layer0_gemm_invariance(
                pipeline, batch_sizes=eff_batch_sizes, device=device, seed=seed
            )
            report["check_c_batch_invariant_triton_overhead"] = {
                "attempted": True,
                "b1_triton_vs_cublas_logits_max_abs_diff": round(b1_vs_cb, 6),
                "b1_triton_vs_cublas_argmax_match": b1_vs_cb_argmax,
                "all_b_triton_full28l_bit_exact": all(
                    v["triton_self_consistent_bit_exact"] for v in check_c_rows.values()
                ),
                "layer0_pure_gemm_invariance": layer0_gemm_check,
                "by_batch_size": check_c_rows,
            }
        else:
            report["check_c_batch_invariant_triton_overhead"] = {
                "attempted": False,
                "reason": (
                    "skipped_by_cfg_branch_only"
                    if cfg_branch_only
                    else ("skipped_by_flag" if not run_batch_invariant else "triton_cuda_backend_unavailable")
                ),
            }

        # -------------------- (b) Real M4 Interleaving with BAGEL DiT at 512x512 & 1024x1024 --------------------
        if ar_b1_keep_runner is None:
            ar_b1_keep_runner = _StaticKvBagelArRunner(
                pipeline, batch_size=1, ctx_len=ctx_len, device=device, use_batch_invariant=False, seed=seed
            )
            ar_b1_keep_runner.capture(warmup_iters=3)

        if not cfg_branch_only:
            check_b_by_res: dict[str, Any] = {}
            for res in resolutions:
                ri = int(res)
                n_steps = dit_steps_512 if ri <= 512 else dit_steps_1024
                check_b_by_res[f"{ri}x{ri}"] = _run_check_b_for_resolution(
                    pipeline,
                    ar_b1_keep_runner,
                    resolution=ri,
                    dit_steps=n_steps,
                    t0_cudagraph_ms=b1_cg,
                    interactive_sla_ms=interactive_sla_ms,
                    guard_ms=guard_ms,
                    device=device,
                )
            report["check_b_m4_dit_interleaving"] = check_b_by_res
        else:
            report["check_b_m4_dit_interleaving"] = {"skipped": True, "reason": "cfg_branch_only"}

        # -------------------- (d) Per-CFG-Branch & Sub-Layer Preemption under CUDA Graph AR --------------------
        if eff_enable_cfg_branch:
            if ar_b2_keep_runner is None:
                ar_b2_keep_runner = _StaticKvBagelArRunner(
                    pipeline, batch_size=2, ctx_len=ctx_len, device=device, use_batch_invariant=False, seed=seed
                )
                ar_b2_keep_runner.capture(warmup_iters=3)
                b2_timing = _time_cuda_fn_ms(ar_b2_keep_runner.replay, device, warmup=warmup, iters=ar_iters)
                b2_cg = float(b2_timing["p50_ms"])

            check_d_by_res: dict[str, Any] = {}
            for res in resolutions:
                ri = int(res)
                d_steps = cfg_branch_dit_steps_512 if ri <= 512 else cfg_branch_dit_steps_1024
                d_toks = cfg_branch_ar_tokens_512 if ri <= 512 else cfg_branch_ar_tokens_1024
                check_d_by_res[f"{ri}x{ri}"] = _run_check_d_cfg_branch_for_resolution(
                    pipeline,
                    ar_b1_keep_runner,
                    ar_b2_keep_runner,
                    resolution=ri,
                    dit_steps=d_steps,
                    ar_tokens_per_req=d_toks,
                    t0_cg_b1_ms=b1_cg,
                    t0_cg_b2_ms=b2_cg,
                    interactive_sla_ms=interactive_sla_ms,
                    guard_ms=guard_ms,
                    device=device,
                    decode_vae_exactness=decode_vae_exactness,
                    seed=52,
                )
            report["check_d_cfg_branch_preemption"] = check_d_by_res

        report["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        report["status"] = "ok"
    finally:
        if ar_b1_keep_runner is not None:
            ar_b1_keep_runner.release()
        if ar_b2_keep_runner is not None:
            ar_b2_keep_runner.release()
        pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        destroy_dist_if_initialized()

    report["elapsed_s"] = round(time.perf_counter() - t_all0, 2)
    return report


def run_synthetic_m4_cudagraph_probe(
    *,
    batch_sizes: Sequence[int] = (1, 2, 4, 8),
    ctx_len: int = DEFAULT_CTX_LEN,
    resolutions: Sequence[int] = (512, 1024),
    interactive_sla_ms: float = DEFAULT_INTERACTIVE_SLA_MS,
    guard_ms: float = DEFAULT_CUDAGRAPH_GUARD_MS,
    run_batch_invariant: bool = True,
    enable_cfg_branch_preempt: bool = False,
    cfg_branch_only: bool = False,
) -> dict[str, Any]:
    """Deterministic pure-Python synthetic Branch 3 probe for CPU unit tests & CI (zero CUDA)."""
    t0_cg_b1 = 13.4
    t0_cg_b2 = 13.95
    t0_eager_b1 = 50.7

    check_a_rows: dict[str, Any] = {}
    for b in batch_sizes:
        bi = int(b)
        cg_ms = t0_cg_b1 + 0.55 * float(bi - 1)
        eg_ms = t0_eager_b1 + 3.4 * float(bi - 1)
        eg_static_ms = eg_ms - 5.2
        check_a_rows[f"B={bi}"] = {
            "batch_size": bi,
            "capture_backend": "synthetic_analytical",
            "cuda_graph_capture_error": "",
            "torch_compile_error": "",
            "eager_interceptor_p50_ms": round(eg_ms, 3),
            "eager_interceptor_p95_ms": round(eg_ms * 1.04, 3),
            "eager_static_kv_p50_ms": round(eg_static_ms, 3),
            "cudagraph_p50_ms": round(cg_ms, 3),
            "cudagraph_p95_ms": round(cg_ms * 1.01, 3),
            "cudagraph_p99_ms": round(cg_ms * 1.02, 3),
            "python_dispatch_tax_ms": round(eg_ms - cg_ms, 3),
            "cudagraph_speedup_vs_eager_x": round(eg_ms / cg_ms, 3),
            "eager_aggregate_tok_per_s": round((bi * 1000.0) / eg_ms, 2),
            "cudagraph_aggregate_tok_per_s": round((bi * 1000.0) / cg_ms, 2),
            "cudagraph_microbatch_speedup_vs_b1_x": round((bi * t0_cg_b1) / cg_ms, 3),
            "eager_microbatch_speedup_vs_b1_x": round((bi * t0_eager_b1) / eg_ms, 3),
        }

    check_b: dict[str, Any] = {}
    t_lay_map = {512: 10.32, 1024: 38.4}
    for r in resolutions:
        ri = int(r)
        t_lay = t_lay_map.get(ri, 10.32 * ((float(ri) / 512.0) ** 2))
        eq3 = evaluate_dual_slo_regimes(
            t0_cudagraph_ms=t0_cg_b1,
            t_lay_ms=t_lay,
            interactive_sla_ms=interactive_sla_ms,
            guard_ms=guard_ms,
            num_layers=DEFAULT_NUM_LAYERS,
        )
        k_50 = int(eq3["interactive_sla_50ms"]["k_clamped"])
        k_2x = int(eq3["strict_2x_cudagraph_t0"]["k_clamped"])
        d_2x = 2.0 * t0_cg_b1
        step_tpot = 28.0 * t_lay + t0_cg_b1
        m4_50_tpot = k_50 * t_lay + t0_cg_b1
        m4_2x_tpot = k_2x * t_lay + t0_cg_b1
        check_b[f"{ri}x{ri}"] = {
            "resolution": f"{ri}x{ri}",
            "height": ri,
            "width": ri,
            "status": "ok",
            "solo_dit": {
                "dit_layer_p50_ms": round(t_lay, 3),
                "dit_28layer_step_ms": round(28.0 * t_lay, 2),
            },
            "eq3_feasibility": eq3,
            "interleaved_policies": {
                "step_level_preemption": {
                    "yield_every_k_layers": DEFAULT_NUM_LAYERS,
                    "tpot_p50_ms": round(step_tpot, 3),
                    "slo_attainment_50ms_pct": 100.0 if step_tpot <= interactive_sla_ms else 0.0,
                    "slo_attainment_2x_t0_pct": 100.0 if step_tpot <= d_2x else 0.0,
                    "miss_ratio_vs_50ms_x": round(step_tpot / interactive_sla_ms, 3),
                },
                "m4_layer_chunk_d50ms": {
                    "yield_every_k_layers": k_50,
                    "tpot_p50_ms": round(m4_50_tpot, 3),
                    "slo_attainment_50ms_pct": 100.0 if m4_50_tpot <= interactive_sla_ms else 0.0,
                    "slo_attainment_2x_t0_pct": 100.0 if m4_50_tpot <= d_2x else 0.0,
                },
                "m4_layer_chunk_2x_t0": {
                    "yield_every_k_layers": k_2x,
                    "tpot_p50_ms": round(m4_2x_tpot, 3),
                    "slo_attainment_50ms_pct": 100.0 if m4_2x_tpot <= interactive_sla_ms else 0.0,
                    "slo_attainment_2x_t0_pct": 100.0 if m4_2x_tpot <= d_2x else 0.0,
                },
            },
        }

    check_c: dict[str, Any] = {"attempted": False}
    if run_batch_invariant:
        c_rows: dict[str, Any] = {}
        for b in batch_sizes:
            bi = int(b)
            stock_ms = float(check_a_rows[f"B={bi}"]["cudagraph_p50_ms"])
            bi_ms = round(stock_ms * 1.035, 3)
            c_rows[f"B={bi}"] = {
                "batch_size": bi,
                "capture_backend": "synthetic_analytical",
                "stock_cudagraph_p50_ms": stock_ms,
                "batch_invariant_cudagraph_p50_ms": bi_ms,
                "overhead_delta_ms": round(bi_ms - stock_ms, 3),
                "overhead_pct": round(((bi_ms / stock_ms) - 1.0) * 100.0, 2),
                "triton_self_consistent_max_abs_diff": 0.0,
                "triton_self_consistent_bit_exact": True,
                "triton_self_consistent_argmax_match_pct": 100.0,
                "cublas_b1_drift_max_abs_diff": 0.0 if bi == 1 else 0.03125,
                "cublas_b1_drift_bit_exact": (bi == 1),
                "triton_vs_cublas_max_abs_diff": 0.015625,
                "triton_vs_cublas_argmax_match_pct": 100.0,
            }
        check_c = {
            "attempted": True,
            "b1_triton_vs_cublas_logits_max_abs_diff": 0.015625,
            "b1_triton_vs_cublas_argmax_match": True,
            "all_b_triton_full28l_bit_exact": True,
            "by_batch_size": c_rows,
        }

    payload: dict[str, Any] = {
        "schema": "morphserve.branch3.m4_cudagraph_sensitivity.v1",
        "mode": "synthetic_cpu",
        "status": "ok",
        "gpu_name": "Synthetic A100-PCIE-40GB",
        "ctx_len": int(ctx_len),
        "batch_sizes": [int(b) for b in batch_sizes],
        "resolutions": [int(r) for r in resolutions],
        "interactive_sla_ms": float(interactive_sla_ms),
        "guard_ms": float(guard_ms),
        "enable_cfg_branch_preempt": bool(enable_cfg_branch_preempt or cfg_branch_only),
        "cfg_branch_only": bool(cfg_branch_only),
        "check_a_ar_decode_cudagraph_vs_eager": {
            "t0_cudagraph_b1_ms": t0_cg_b1,
            "t0_cudagraph_b2_ms": t0_cg_b2,
            "t0_eager_b1_ms": t0_eager_b1,
            "b1_python_dispatch_tax_ms": round(t0_eager_b1 - t0_cg_b1, 3),
            "by_batch_size": check_a_rows,
        },
        "check_b_m4_dit_interleaving": check_b,
        "check_c_batch_invariant_triton_overhead": check_c,
        "elapsed_s": 0.0,
    }

    if enable_cfg_branch_preempt or cfg_branch_only:
        from morphserve.bench.cg_preempt_probe_driver import evaluate_cfg_branch_feasibility_matrix

        d_2x = 2.0 * t0_cg_b1
        check_d: dict[str, Any] = {}
        for r in resolutions:
            ri = int(r)
            t_lay = t_lay_map.get(ri, 10.32 * ((float(ri) / 512.0) ** 2))
            t_br = round(t_lay / 3.0, 3)
            t_attn = round(t_br * 0.32, 3)
            t_mlp = round(t_br * 0.68, 3)
            feas = evaluate_cfg_branch_feasibility_matrix(
                t0_cg_b1_ms=t0_cg_b1,
                t0_cg_b2_ms=t0_cg_b2,
                t_grouped_layer_ms=t_lay,
                t_cfg_branch_ms=t_br,
                t_sublayer_max_ms=max(t_attn, t_mlp),
                interactive_sla_ms=interactive_sla_ms,
                guard_ms=guard_ms,
                num_layers=DEFAULT_NUM_LAYERS,
                num_branches=3,
            )
            step_ms = 28.0 * t_lay
            k_br_50 = int(feas["by_granularity"]["cfg_branch"]["interactive_sla_50ms_b1"]["k_clamped"])
            k_br_2x = int(feas["by_granularity"]["cfg_branch"]["strict_2x_cg_b1"]["k_clamped"])
            k_gr_50 = int(feas["by_granularity"]["grouped_layer"]["interactive_sla_50ms_b1"]["k_clamped"])
            k_gr_2x = int(feas["by_granularity"]["grouped_layer"]["strict_2x_cg_b1"]["k_clamped"])

            def _syn_row(pol: str, gran: str, s_mode: str, scen: str, tgt: float, tpot: float, ttft: float, coal: float) -> dict[str, Any]:
                return {
                    "policy": pol,
                    "granularity": gran,
                    "step_mode": s_mode,
                    "scenario": scen,
                    "target_slo_ms": round(tgt, 3),
                    "ttft_p50_ms": round(ttft, 3),
                    "ttft_p95_ms": round(ttft * 1.05, 3),
                    "ttft_max_ms": round(ttft * 1.05, 3),
                    "ttft_meets_250ms_sla": bool(ttft * 1.05 <= 250.0),
                    "tpot_p50_ms": round(tpot, 3),
                    "tpot_p95_ms": round(tpot * 1.02, 3),
                    "tpot_p99_ms": round(tpot * 1.03, 3),
                    "tpot_max_ms": round(tpot * 1.04, 3),
                    "slo_attainment_target_pct": 100.0 if (tpot * 1.03 <= tgt) else 0.0,
                    "slo_attainment_2x_cg_pct": 100.0 if (tpot * 1.03 <= d_2x) else 0.0,
                    "slo_attainment_50ms_pct": 100.0 if (tpot * 1.03 <= interactive_sla_ms) else 0.0,
                    "coalesce_rate_pct": round(coal, 1),
                    "dit_latent_bit_exact_vs_own_solo": True,
                }

            scens: dict[str, Any] = {}
            for skey, sname, t_ar, coal_pct in (
                ("live_preemption_1ar", "1ar", t0_cg_b1, 0.0),
                ("live_preemption_2ar_antiphase", "2ar_antiphase", t0_cg_b2, 92.0),
            ):
                scens[skey] = {
                    "step_level_1tok": _syn_row("step_level_1tok", "step", "step_1tok", sname, d_2x, step_ms + t_ar, step_ms - 45.0 + t_ar, coal_pct),
                    "step_level_wt": _syn_row("step_level_wt", "step", "step_wt", sname, d_2x, t_ar, step_ms - 45.0 + t_ar, coal_pct),
                    "per_layer_grouped_d50ms": _syn_row("per_layer_grouped_d50ms", "grouped_layer", "edf", sname, interactive_sla_ms, k_gr_50 * t_lay + t_ar, t_lay + t_ar, coal_pct),
                    "per_layer_grouped_2x_cg": _syn_row("per_layer_grouped_2x_cg", "grouped_layer", "edf", sname, d_2x, k_gr_2x * t_lay + t_ar, t_lay + t_ar, coal_pct),
                    "cfg_branch_d50ms": _syn_row("cfg_branch_d50ms", "cfg_branch", "edf", sname, interactive_sla_ms, k_br_50 * t_br + t_ar, t_br + t_ar, coal_pct),
                    "cfg_branch_2x_cg": _syn_row("cfg_branch_2x_cg", "cfg_branch", "edf", sname, d_2x, k_br_2x * t_br + t_ar, t_br + t_ar, coal_pct),
                    "cfg_branch_sublayer_2x_cg": _syn_row("cfg_branch_sublayer_2x_cg", "cfg_branch_sublayer", "edf", sname, d_2x, t_mlp + t_ar, t_mlp + t_ar, coal_pct),
                }

            check_d[f"{ri}x{ri}"] = {
                "resolution": f"{ri}x{ri}",
                "height": ri,
                "width": ri,
                "status": "ok",
                "t0_cg_b1_ms": t0_cg_b1,
                "t0_cg_b2_ms": t0_cg_b2,
                "d_2x_cg_ms": round(d_2x, 3),
                "isolated_quantum_profile": {
                    "stock_3way_grouped_layer": {"mean_ms": round(t_lay, 3), "p50_ms": round(t_lay, 3), "p95_ms": round(t_lay * 1.02, 3), "cv_pct": 1.2, "step_mean_ms": round(step_ms, 2)},
                    "cfg_branch_layer": {"mean_ms": t_br, "p50_ms": t_br, "p95_ms": round(t_br * 1.02, 3), "cv_pct": 1.4, "step_mean_ms": round(step_ms * 1.01, 2), "unbatching_overhead_pct": 1.0, "quantum_reduction_vs_grouped_x": 3.0},
                    "cfg_branch_sublayer": {"attn": {"mean_ms": t_attn, "p50_ms": t_attn, "p95_ms": round(t_attn * 1.03, 3), "cv_pct": 1.5}, "mlp": {"mean_ms": t_mlp, "p50_ms": t_mlp, "p95_ms": round(t_mlp * 1.02, 3), "cv_pct": 1.3}, "max_sublayer_p50_ms": max(t_attn, t_mlp), "overhead_vs_stock_pct": 1.5},
                },
                "analytical_eq1_feasibility": feas,
                **scens,
                "b1_image_exactness": {
                    "vae_decoded": False,
                    "cfg_branch_preempt_vs_cfg_branch_solo": {"latent_bit_exact": True, "latent_max_abs_diff": 0.0, "latent_sha256_match": True, "image_sha256_match": True, "ssim": 1.0},
                    "cfg_branch_sublayer_preempt_vs_cfg_branch_solo": {"latent_bit_exact": True, "latent_max_abs_diff": 0.0, "latent_sha256_match": True, "image_sha256_match": True, "ssim": 1.0},
                },
            }
        payload["check_d_cfg_branch_preemption"] = check_d

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MorphServe Branch 3: Standalone 1xA100 CUDA-Graph / torch.compile "
            "M4 Preemption Sensitivity & Batch-Invariant Triton GEMM Microbenchmark"
        )
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to BAGEL-7B-MoT checkpoint (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=DEFAULT_BATCH_SIZES,
        help=f"Comma-separated AR decode batch sizes (default: {DEFAULT_BATCH_SIZES})",
    )
    parser.add_argument(
        "--ctx-len",
        type=int,
        default=DEFAULT_CTX_LEN,
        help=f"Static pre-allocated KV context length in tokens (default: {DEFAULT_CTX_LEN})",
    )
    parser.add_argument(
        "--resolutions",
        type=str,
        default=DEFAULT_RESOLUTIONS,
        help=f"Comma-separated square DiT resolutions to test (default: {DEFAULT_RESOLUTIONS})",
    )
    parser.add_argument(
        "--interactive-sla-ms",
        type=float,
        default=DEFAULT_INTERACTIVE_SLA_MS,
        help=f"Interactive human-reading TPOT SLA D_ar in ms (default: {DEFAULT_INTERACTIVE_SLA_MS})",
    )
    parser.add_argument(
        "--guard-ms",
        type=float,
        default=DEFAULT_CUDAGRAPH_GUARD_MS,
        help=f"Preemption guard margin t_grd in ms for CUDA-Graphed AR (default: {DEFAULT_CUDAGRAPH_GUARD_MS})",
    )
    parser.add_argument("--warmup", type=int, default=5, help="CUDA Graph / timing warmup iterations")
    parser.add_argument("--ar-iters", type=int, default=25, help="Timed CUDA-Graphed AR decode iterations")
    parser.add_argument("--eager-iters", type=int, default=10, help="Timed Eager AR decode iterations")
    parser.add_argument("--dit-steps-512", type=int, default=3, help="DiT denoising steps measured at 512x512")
    parser.add_argument("--dit-steps-1024", type=int, default=2, help="DiT denoising steps measured at 1024x1024")
    parser.add_argument(
        "--skip-batch-invariant",
        action="store_true",
        help="Skip Check (c) batch_invariant_decode Triton GEMM overhead & exactness sweep",
    )
    parser.add_argument(
        "--enable-cfg-branch-preempt",
        action="store_true",
        help=(
            "Enable Check (d): Per-CFG-branch (~13.5 ms) & Attn/MLP sub-layer (~8.9 ms) "
            "preemption under B=1 / coalesced B=2 CUDA Graph AR decode with B=1 image bit-exactness"
        ),
    )
    parser.add_argument(
        "--cfg-branch-only",
        action="store_true",
        help="Fast focused mode: run Check (a) B=1,2 CG calibration + full Check (d), skipping Check (b) & Check (c)",
    )
    parser.add_argument(
        "--cfg-branch-dit-steps-512",
        type=int,
        default=4,
        help="BAGEL num_timesteps for Check (d) at 512x512 (4 -> 3 Euler steps, default: 4)",
    )
    parser.add_argument(
        "--cfg-branch-dit-steps-1024",
        type=int,
        default=3,
        help="BAGEL num_timesteps for Check (d) at 1024x1024 (3 -> 2 Euler steps, default: 3)",
    )
    parser.add_argument(
        "--cfg-branch-ar-tokens-512",
        type=int,
        default=16,
        help="AR decode tokens per request in Check (d) at 512x512 (default: 16)",
    )
    parser.add_argument(
        "--cfg-branch-ar-tokens-1024",
        type=int,
        default=24,
        help="AR decode tokens per request in Check (d) at 1024x1024 (default: 24)",
    )
    parser.add_argument(
        "--skip-vae-exactness",
        action="store_true",
        help="Skip FLUX VAE RGB decoding in Check (d) (still checks full latent bit-exactness)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run deterministic analytical CPU mode without loading BAGEL weights or CUDA",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output-json",
        "--out",
        dest="output_json",
        type=str,
        default="",
        help="Output JSON report path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    batch_sizes = parse_csv_ints(args.batch_sizes, name="batch_sizes")
    resolutions = parse_csv_ints(args.resolutions, name="resolutions")

    if args.synthetic:
        report = run_synthetic_m4_cudagraph_probe(
            batch_sizes=batch_sizes,
            ctx_len=args.ctx_len,
            resolutions=resolutions,
            interactive_sla_ms=args.interactive_sla_ms,
            guard_ms=args.guard_ms,
            run_batch_invariant=not args.skip_batch_invariant,
            enable_cfg_branch_preempt=args.enable_cfg_branch_preempt,
            cfg_branch_only=args.cfg_branch_only,
        )
    else:
        report = run_live_m4_cudagraph_probe(
            model_dir=Path(args.model_dir),
            device_idx=args.device,
            batch_sizes=batch_sizes,
            ctx_len=args.ctx_len,
            resolutions=resolutions,
            interactive_sla_ms=args.interactive_sla_ms,
            guard_ms=args.guard_ms,
            warmup=args.warmup,
            ar_iters=args.ar_iters,
            eager_iters=args.eager_iters,
            dit_steps_512=args.dit_steps_512,
            dit_steps_1024=args.dit_steps_1024,
            run_batch_invariant=not args.skip_batch_invariant,
            enable_cfg_branch_preempt=args.enable_cfg_branch_preempt,
            cfg_branch_only=args.cfg_branch_only,
            cfg_branch_dit_steps_512=args.cfg_branch_dit_steps_512,
            cfg_branch_dit_steps_1024=args.cfg_branch_dit_steps_1024,
            cfg_branch_ar_tokens_512=args.cfg_branch_ar_tokens_512,
            cfg_branch_ar_tokens_1024=args.cfg_branch_ar_tokens_1024,
            decode_vae_exactness=not args.skip_vae_exactness,
            seed=args.seed,
        )

    txt = json.dumps(report, indent=2)
    print(txt, flush=True)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt + "\n", encoding="utf-8")
    return 0


__all__ = [
    "DEFAULT_BATCH_SIZES",
    "DEFAULT_CTX_LEN",
    "DEFAULT_CUDAGRAPH_GUARD_MS",
    "DEFAULT_INTERACTIVE_SLA_MS",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_NUM_LAYERS",
    "DEFAULT_RESOLUTIONS",
    "Eq3FeasibilityResult",
    "build_arg_parser",
    "evaluate_dual_slo_regimes",
    "evaluate_eq3_feasibility",
    "main",
    "parse_csv_ints",
    "run_live_m4_cudagraph_probe",
    "run_synthetic_m4_cudagraph_probe",
]


if __name__ == "__main__":
    raise SystemExit(main())
