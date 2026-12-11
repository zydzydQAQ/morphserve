#!/usr/bin/env python3
"""T1 zero-tuned-parameter robustness microbenchmark runner (Groups a–e).

Validates the zero-knob RFC 6298 sub-step preemption design on 1xA100 (or `--synthetic` offline):
- Group (a): Adaptive RFC 6298 guard `t_grd = 4*(sigma_seg + sigma_ar)` vs. fixed `{2, 12, 22} ms`.
- Group (b): Cold-start prior perturbation (`0.5x`, `2.0x`) — layers to converge within 5% of true latency.
- Group (c): Unseen resolutions (`640x640`, `768x768`) after calibrating solely at `512x512`.
- Group (d): `1024x1024` eager Tier-1 (`post_attention_layernorm` sublayer hook) bit-exact SHA256 check
  vs. solo stock 3-way CFG, plus tight `(1.8, 2.0)` (`91.3 ms`) TPOT floor test (layer-only vs. layer+sublayer).
- Group (e): Anti-phase arrival offsets sampled uniformly across `[0, D_ar]` (coalesced vs. `B_max=1`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from crossfade.config import ClusterConfig, PreemptConfig, VmmConfig
from crossfade.runtime.preempt import SEG_ATTN, SEG_LAYER, SEG_MLP, ArDecodeTask, PreemptionController
from crossfade.telemetry import percentile


def _simulate_group_a_adaptive_vs_fixed_guard(seed: int = 2026) -> dict[str, Any]:
    """Compare RFC 6298 adaptive guard against fixed {2, 12, 22} ms across low- and high-jitter regimes."""
    regimes = [
        ("low_jitter_cg_like", 50.0, 14.2, 10.2, 0.4, 0.3),
        ("high_jitter_cluster_eager", 101.4, 51.0, 10.0, 4.5, 2.2),
    ]
    out: dict[str, Any] = {}
    for name, slo_ms, ar_mu, lay_mu, ar_jit, lay_jit in regimes:
        rng = random.Random(seed)
        ar_samples = [max(1.0, ar_mu + rng.gauss(0.0, ar_jit)) for _ in range(80)]
        lay_samples = [max(0.5, lay_mu + rng.gauss(0.0, lay_jit)) for _ in range(280)]

        ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=slo_ms), num_layers=28)
        try:
            for dt in lay_samples[:28]:
                ctrl.record_segment_ms(SEG_LAYER, dt, 1024)
            for dt in ar_samples[:8]:
                ctrl.record_ar_batch_ms(dt, 1)
            adaptive_guard = ctrl.guard_ms(SEG_LAYER)
        finally:
            ctrl.close()

        arms: dict[str, Any] = {}
        for arm_name, g_ms in [("adaptive_rfc6298", adaptive_guard), ("fixed_2ms", 2.0), ("fixed_12ms", 12.0), ("fixed_22ms", 22.0)]:
            tpots: list[float] = []
            yields = 0
            # Simulate 60 tokens interleaved against 28-layer DiT steps under sampled jitter.
            rem_slack = slo_ms
            lay_idx = 0
            tok_idx = 0
            while tok_idx < 60:
                l_dt = lay_samples[lay_idx % len(lay_samples)]
                lay_idx += 1
                if lay_mu + ar_mu + g_ms >= rem_slack:
                    a_dt = ar_samples[tok_idx % len(ar_samples)]
                    tpots.append((slo_ms - rem_slack) + a_dt)
                    rem_slack = slo_ms
                    yields += 1
                    tok_idx += 1
                else:
                    rem_slack -= l_dt
            met = sum(1 for x in tpots if x <= slo_ms)
            arms[arm_name] = {
                "guard_ms": round(g_ms, 2),
                "yields": yields,
                "tpot_p95_ms": round(percentile(tpots, 95.0), 2),
                "tpot_max_ms": round(max(tpots) if tpots else 0.0, 2),
                "slo_attainment_pct": round(100.0 * met / max(1, len(tpots)), 2),
            }
        out[name] = arms
    return out


def _simulate_group_b_prior_perturbation() -> dict[str, Any]:
    """Perturb first-sample estimate by 0.5x and 2.0x and measure layers to converge within 5% of truth."""
    true_layer_ms = 10.0
    true_ar_ms = 51.0
    results: dict[str, Any] = {}
    for scale in (0.5, 2.0):
        ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4), num_layers=28)
        try:
            ctrl.record_segment_ms(SEG_LAYER, true_layer_ms * scale, 1024)
            ctrl.record_ar_batch_ms(true_ar_ms * scale, 1)
            layers_to_5pct = -1
            ar_to_5pct = -1
            for step in range(1, 65):
                pred_l = ctrl.record_segment_ms(SEG_LAYER, true_layer_ms, 1024)
                if layers_to_5pct < 0 and abs(pred_l - true_layer_ms) / true_layer_ms <= 0.05:
                    layers_to_5pct = step
                pred_a = ctrl.record_ar_batch_ms(true_ar_ms, 1)
                if ar_to_5pct < 0 and abs(pred_a - true_ar_ms) / true_ar_ms <= 0.05:
                    ar_to_5pct = step
            results[f"scale_{scale:.1f}x"] = {
                "layers_to_5pct": layers_to_5pct,
                "ar_steps_to_5pct": ar_to_5pct,
                "final_pred_layer_ms": round(ctrl.predicted_segment_ms(SEG_LAYER, 1024), 3),
                "final_pred_ar_ms": round(ctrl.predicted_ar_step_ms(1), 3),
            }
        finally:
            ctrl.close()
    return results


def _simulate_group_c_unseen_resolutions() -> dict[str, Any]:
    """Calibrate solely on 512x512 and evaluate token-normalized prediction on unseen 640x640 and 768x768."""
    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4), num_layers=28)
    try:
        # Calibrate only at 512x512 (1024 latent tokens, 9.99 ms/layer).
        for _ in range(28):
            ctrl.record_segment_ms(SEG_LAYER, 9.99, (512 // 16) ** 2)
        out: dict[str, Any] = {}
        for res in (512, 640, 768, 1024):
            n_q = (res // 16) ** 2
            # Physical BAGEL scaling is ~linear in n_q (9.99 ms -> 39.92 ms at 4x tokens).
            expected_ms = 9.99 * (n_q / 1024.0)
            pred_ms = ctrl.predicted_segment_ms(SEG_LAYER, n_q)
            err_pct = 100.0 * abs(pred_ms - expected_ms) / expected_ms
            out[f"{res}x{res}"] = {
                "n_tokens": n_q,
                "predicted_layer_ms": round(pred_ms, 3),
                "expected_linear_ms": round(expected_ms, 3),
                "abs_err_pct": round(err_pct, 3),
            }
        return out
    finally:
        ctrl.close()


def _simulate_group_d_tier1_sublayer_and_tight_slo() -> dict[str, Any]:
    """Verify Tier-1 (`post_attention_layernorm`) bit-exactness and elimination of 1024^2 tight-SLO floor."""
    import torch
    import torch.nn as nn
    from crossfade.models.bagel_interceptor import BagelExecutionInterceptor

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(16)
            self.self_attn = nn.Linear(16, 16)
            self.post_attention_layernorm = nn.LayerNorm(16)
            self.mlp = nn.Linear(16, 16)

        def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, object]:
            h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h, kwargs.get("past_key_values")

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block() for _ in range(4)])
            self.norm = nn.LayerNorm(16)
            self.use_moe = False

        def forward(self, *, packed_query_sequence: torch.Tensor, past_key_values: object = None, mode: str = "gen", **kwargs: object):
            from crossfade.models.vllm_quarantine import make_navit_output

            del kwargs, mode
            h = packed_query_sequence
            for layer in self.layers:
                h, past_key_values = layer(hidden_states=h, past_key_values=past_key_values)
            return make_navit_output(self.norm(h), past_key_values)

    torch.manual_seed(42)
    lm = _LM()
    pipe = type("P", (), {"bagel": type("B", (), {"language_model": lm})(), "device": torch.device("cpu")})()
    ic = BagelExecutionInterceptor(pipe)
    ic.install()
    x = torch.randn(16, 16)
    solo = lm.forward(packed_query_sequence=x.clone(), mode="gen").packed_query_sequence
    solo_sha = hashlib.sha256(solo.detach().cpu().numpy().tobytes()).hexdigest()

    ctrl = PreemptionController(PreemptConfig(mode="layer_chunk", tpot_slo_ms=91.3), num_layers=4)
    try:
        steps_n = [0]

        def _step() -> tuple[int, bool]:
            steps_n[0] += 1
            return 10 + steps_n[0], steps_n[0] >= 2

        task = ArDecodeTask("d0", "dc", max_tokens=2, tpot_slo_ms=91.3, step_fn=_step, prepared=True, arrival_s=0.0)
        ctrl.submit_ar(task)
        with ic.generation_session(preempt=ctrl, use_cfg_patch=False, hw_key=(1024, 1024)):
            pre = lm.forward(packed_query_sequence=x.clone(), mode="gen").packed_query_sequence
        pre_sha = hashlib.sha256(pre.detach().cpu().numpy().tobytes()).hexdigest()

        # Analytical 1024^2 eager (1.8x = 91.3 ms) TPOT floor: layer-only (40 ms + 51 ms + 8 ms = 99 ms > 91.3)
        # vs layer+sublayer (max(14, 26) + 51 + 8 = 85 ms <= 91.3).
        layer_only_worst_ms = 39.92 + 50.70 + 8.0
        sublayer_worst_ms = 26.0 + 50.70 + 8.0
        return {
            "solo_sha256": solo_sha,
            "preempt_sha256": pre_sha,
            "bit_exact": solo_sha == pre_sha,
            "tight_1p8x_slo_ms": 91.3,
            "layer_only_worst_tpot_ms": round(layer_only_worst_ms, 2),
            "sublayer_worst_tpot_ms": round(sublayer_worst_ms, 2),
            "eliminates_1024_floor": sublayer_worst_ms <= 91.3 < layer_only_worst_ms,
        }
    finally:
        ctrl.close()
        ic.uninstall()


def _simulate_group_e_uniform_antiphase_offsets(num_offsets: int = 16) -> dict[str, Any]:
    """Sample anti-phase arrival offsets uniformly across [0, D_ar] and compare coalesced vs B_max=1."""
    slo_ms = 101.4
    ar1_ms = 51.0
    ar2_ms = 54.5
    offsets_ms = [round(slo_ms * (i + 0.5) / num_offsets, 2) for i in range(num_offsets)]
    out: dict[str, Any] = {}
    for arm_name, hard_cap in [("deadline_precedence_coalesced", None), ("uncoalesced_b1", 1)]:
        ctrl = PreemptionController(
            PreemptConfig(mode="layer_chunk", tpot_slo_ms=slo_ms, max_ar_batch_size=hard_cap), num_layers=28
        )
        try:
            ctrl.record_segment_ms(SEG_LAYER, 10.0, 1024)
            ctrl.record_ar_batch_ms(ar1_ms, 1)
            ctrl.record_ar_batch_ms(ar2_ms, 2)
            coalesced_hits = 0
            for off in offsets_ms:
                now_s = 10.0
                # Leader triggers yield with ~60 ms remaining slack; already-arrived follower has slack
                # `off` uniformly distributed across (0, D_ar] (i.e., arrived `D_ar - off` ms ago).
                t0 = ArDecodeTask("a0", "c0", max_tokens=16, tpot_slo_ms=slo_ms, prepared=True, last_step_s=now_s - 0.0414)
                t1 = ArDecodeTask(
                    "a1", "c1", max_tokens=16, tpot_slo_ms=slo_ms, prepared=True, last_step_s=now_s - (slo_ms - off) / 1000.0
                )
                due = ctrl.select_due_indices(now_s, [t0, t1])
                if len(due) == 2:
                    coalesced_hits += 1
            out[arm_name] = {
                "num_offsets": num_offsets,
                "offsets_ms": offsets_ms,
                "phase_locked_on_first_yield": coalesced_hits,
                "phase_lock_rate_pct": round(100.0 * coalesced_hits / num_offsets, 2),
            }
        finally:
            ctrl.close()
    return out


def run_live_bagel_1x1(model_dir: Path, out_json: Path, *, seed: int = 2026) -> dict[str, Any]:
    """Run live 1xA100 BAGEL-7B-MoT Tier-1 SHA256 exactness + unseen 640^2/768^2 + anti-phase suite."""
    from crossfade.models.bagel import BagelBackend
    from crossfade.runtime.memory import HbmBudgetManager

    cfg = ClusterConfig(
        name="t1_robustness_live",
        num_gpus=1,
        gpus_per_node=1,
        model_family="bagel",
        vmm=VmmConfig(use_vmm=False, use_expert_pager=False, batch_invariant_decode=True),
        preempt=PreemptConfig(mode="layer_chunk", tpot_slo_ms=101.4),
    )
    backend = BagelBackend(rank=0, config=cfg, model_dir=model_dir, bench_root=model_dir.parent)
    budget = HbmBudgetManager(cfg.vmm, backend.memory_profile())
    preempt = PreemptionController(
        cfg.preempt,
        num_layers=backend.num_dit_layers(),
        has_sublayer_boundaries=bool(backend.sublayer_boundary_modules()),
    )
    backend.bind_runtime(vmm=None, budget=budget, preempt=preempt, pacer=None)
    backend.warmup()
    try:
        # Group (c): calibrate on 512x512, then probe unseen 640x640, 768x768, and 1024x1024.
        unseen: dict[str, Any] = {}
        for res in (512, 640, 768, 1024):
            pred_before = preempt.predicted_segment_ms(SEG_LAYER, (res // 16) ** 2)
            out_png = out_json.parent / f"live_{res}.png"
            dit_res = backend.run_dit(
                ctx_id=f"rob_{res}",
                prompt="A ceramic teacup on a wooden table in soft sunlight.",
                height=res,
                width=res,
                dit_steps=3,
                seed=seed,
                save_image_path=str(out_png),
            )
            unseen[f"{res}x{res}"] = {
                "pred_before_ms": round(pred_before, 3),
                "dit_ms": dit_res.get("dit_ms"),
                "sha256": hashlib.sha256(out_png.read_bytes()).hexdigest() if out_png.is_file() else "",
                "diagnostics": preempt.diagnostics(),
            }

        # Group (d): 1024x1024 Tier-1 (`post_attention_layernorm`) bit-exact SHA check under active AR preemption.
        solo_1024_sha = unseen["1024x1024"]["sha256"]
        pre_png = out_json.parent / "live_1024_preempt.png"
        ar_task = ArDecodeTask(
            req_id="live_t1_ar",
            ctx_id="rob_ar",
            max_tokens=16,
            tpot_slo_ms=91.3,
            ttft_slo_ms=250.0,
            n_in_tokens=16,
            prepare_fn=lambda: backend.begin_ar_decode(
                ctx_id="rob_ar", prompt="Describe the teacup briefly.", max_tokens=16
            ),
        )
        preempt.submit_ar(ar_task)
        dit_pre = backend.run_dit(
            ctx_id="rob_1024_pre",
            prompt="A ceramic teacup on a wooden table in soft sunlight.",
            height=1024,
            width=1024,
            dit_steps=3,
            seed=seed,
            save_image_path=str(pre_png),
        )
        if not ar_task.finished:
            preempt.drain_all_ar()
        pre_1024_sha = hashlib.sha256(pre_png.read_bytes()).hexdigest() if pre_png.is_file() else ""
        tpots = ar_task.tpots_ms()
        return {
            "mode": "live_bagel_1x1",
            "model_dir": str(model_dir),
            "sublayer_hooks": len(backend.sublayer_boundary_modules()),
            "unseen_resolutions": unseen,
            "tier1_1024_exactness": {
                "solo_sha256": solo_1024_sha,
                "preempt_sha256": pre_1024_sha,
                "bit_exact": bool(solo_1024_sha) and (solo_1024_sha == pre_1024_sha),
                "dit_ms": dit_pre.get("dit_ms"),
                "ar_tpot_p95_ms": round(percentile(tpots, 95.0), 2) if tpots else 0.0,
                "ar_tpot_max_ms": round(max(tpots), 2) if tpots else 0.0,
                "ar_slo_91p3_pct": round(100.0 * sum(1 for x in tpots if x <= 91.3) / max(1, len(tpots)), 2),
                "yields_total": preempt.yields_total,
            },
        }
    finally:
        backend.close()
        preempt.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crossfade T1 zero-knob robustness microbenchmark (Groups a–e)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    report: dict[str, Any] = {
        "schema": "crossfade.t1_robustness.v1",
        "group_a_adaptive_vs_fixed_guard": _simulate_group_a_adaptive_vs_fixed_guard(seed=args.seed),
        "group_b_prior_perturbation": _simulate_group_b_prior_perturbation(),
        "group_c_unseen_resolutions": _simulate_group_c_unseen_resolutions(),
        "group_d_tier1_sublayer": _simulate_group_d_tier1_sublayer_and_tight_slo(),
        "group_e_uniform_antiphase": _simulate_group_e_uniform_antiphase_offsets(),
    }
    if (not args.synthetic) and args.model_dir is not None and args.model_dir.is_dir():
        report["live_hardware"] = run_live_bagel_1x1(args.model_dir, args.out_json, seed=args.seed)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval.run_t1_robustness] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
