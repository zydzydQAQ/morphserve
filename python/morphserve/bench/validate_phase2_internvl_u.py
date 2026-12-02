"""Phase-2 Milestone M2.4: Unified `MorphServeClusterEngine` Dual-Regime Multi-Turn `InternVL-U` (`bridge_mllm_dit`)."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable

from morphserve.bench.exactness import ExactnessEvaluator
from morphserve.bench.harness import (
    BenchmarkRunner,
    effective_steady_window_s,
    local_tmp_base,
    parse_csv_strings,
    resolve_sources_dir,
    write_json_report,
)
from morphserve.bench.interleaved_bench import (
    InterleavedSession,
    InterleavedTurn,
    POST_DIT_INSPECT_PROMPT,
    REFINEMENT_TEMPLATES,
    WorkloadSuite,
    load_burstgpt_interarrivals,
    load_gentd26_interarrivals,
)
from morphserve.engine.config import (
    EnginePolicyConfig,
    RunWindowOptions,
    SELECTABLE_POLICIES,
    WorkerBudgetPlanner,
    is_valid_policy_name,
)
from morphserve.engine.workload import build_time_window_suite

DEFAULT_INTERNVLU_ARRIVAL_DURATION_S = 180.0
DEFAULT_INTERNVLU_WARMUP_S = 30.0
DEFAULT_INTERNVLU_STEADY_S = 120.0
DEFAULT_INTERNVLU_COOLDOWN_S = 30.0

_FALLBACK_IMG_PROMPTS = (
    "A cinematic minimalist Japanese tea room overlooking a snowy bamboo garden at dusk.",
    "Macro photograph of a mechanical watch movement with sapphire gears on dark slate.",
    "Watercolor architectural sketch of a coastal lighthouse under dramatic cumulus clouds.",
    "Studio product shot of a ceramic pour-over coffee dripper beside roasted beans.",
    "A serene alpine cabin beside an emerald glacial lake under soft morning light.",
    "A vibrant glass conservatory filled with botanical ferns and warm sunlit mist.",
)
_FALLBACK_VQA_PAIRS = (
    (
        "Summarize in two sentences why compact bridge conditioning lowers cross-GPU state transfer cost.",
        "Now compare how multi-turn visual feedback changes GPU memory residency compared to single-turn generation.",
    ),
    (
        "List three differences between autoregressive causal decoding and bidirectional diffusion steps.",
        "Explain in two concise sentences how layer-chunked preemption protects interactive AR token latency.",
    ),
)


def _load_optional_bench_prompts(bench_root: Path | None) -> tuple[list[dict[str, str]], list[str]]:
    mmvet_items: list[dict[str, str]] = []
    geneval_prompts: list[str] = []
    if bench_root is None or not Path(bench_root).is_dir():
        return mmvet_items, geneval_prompts
    root = Path(bench_root)
    if (mmvet_json := root / "mmvet_questions.json").is_file():
        try:
            mmvet_items = [
                {"image_path": str(it["image_path"]), "question": str(it.get("question", "")).strip(), "answer": str(it.get("answer", "")).strip()}
                for it in json.loads(mmvet_json.read_text(encoding="utf-8"))
                if it.get("image_path") and (root / str(it["image_path"])).is_file()
            ]
        except Exception:
            mmvet_items.clear()
    if (acc_json := root / "suites/accuracy_geneval_mmvet.json").is_file():
        try:
            geneval_prompts = [
                p for s in WorkloadSuite.load_json(acc_json).sessions
                if s.source_dataset == "geneval" and s.turns and (p := str(s.turns[0].prompt).strip())
            ]
        except Exception:
            geneval_prompts.clear()
    if not geneval_prompts and (gv_jsonl := resolve_sources_dir(root) / "geneval_evaluation_metadata.jsonl").is_file():
        try:
            geneval_prompts = [
                p for line in gv_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip() and (p := str(json.loads(line).get("prompt", "")).strip())
            ]
        except Exception:
            geneval_prompts.clear()
    return mmvet_items, geneval_prompts


def build_internvlu_suite(
    num_sessions: int = 48, offered_qps: float = 1.6, *, highres_size: int = 1024, bench_root: Path | None = None
) -> WorkloadSuite:
    """Construct genuine 2-4 turn multi-turn interleaved `InternVL-U` (`bridge_mllm_dit`) suite."""
    mmvet_items, geneval_prompts = _load_optional_bench_prompts(bench_root)
    gen_pool = geneval_prompts or list(_FALLBACK_IMG_PROMPTS)
    has_real_mmvet = len(mmvet_items) >= 2
    src_tag = "interleaved_bench_v2" if (has_real_mmvet or geneval_prompts) else "internvlu_multiturn_fallback"
    gen_src = "geneval" if geneval_prompts else src_tag

    sessions: list[InterleavedSession] = []
    t_off, dt_base = 0.0, 1.0 / max(0.1, float(offered_qps))
    for i in range(int(num_sessions)):
        if i > 0:
            t_off += dt_base * (0.25 if (i % 4 != 0) else 2.95)
        slot, res = i % 10, int(highres_size) if (i % 4 == 1) else 512
        gen_p, ref_p = gen_pool[i % len(gen_pool)], REFINEMENT_TEMPLATES[i % len(REFINEMENT_TEMPLATES)]
        if slot in (0, 2, 5, 8):
            sessions.append(InterleavedSession(
                session_id=f"ivlu_cocreate_{i:03d}", quadrant="interleaved_co_creation",
                source_dataset=gen_src, arrival_offset_s=round(t_off, 3),
                turns=[
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only",
                                    prompt=f"Plan the key visual subjects, framing, and lighting in two concise sentences before generating: {gen_p}",
                                    image_paths=[], max_ar_tokens=48, use_prev_image=False),
                    InterleavedTurn(turn_idx=1, modality_plan="dit_t2i", prompt=gen_p, image_paths=[],
                                    height=res, width=res, dit_steps=16, use_prev_image=False),
                    InterleavedTurn(turn_idx=2, modality_plan="ar_only", prompt=POST_DIT_INSPECT_PROMPT,
                                    image_paths=[], max_ar_tokens=48, use_prev_image=True),
                ],
            ))
        elif slot in (1, 4, 7):
            sessions.append(InterleavedSession(
                session_id=f"ivlu_edit4_{i:03d}", quadrant="multiturn_edit",
                source_dataset=gen_src, arrival_offset_s=round(t_off, 3),
                turns=[
                    InterleavedTurn(turn_idx=0, modality_plan="dit_t2i", prompt=gen_p, image_paths=[],
                                    height=res, width=res, dit_steps=16, use_prev_image=False),
                    InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt=POST_DIT_INSPECT_PROMPT,
                                    image_paths=[], max_ar_tokens=48, use_prev_image=True),
                    InterleavedTurn(turn_idx=2, modality_plan="dit_edit", prompt=ref_p, image_paths=[],
                                    height=res, width=res, dit_steps=16, use_prev_image=True),
                    InterleavedTurn(turn_idx=3, modality_plan="ar_only",
                                    prompt="Verify whether the requested visual refinement was faithfully applied and describe the updated scene concisely.",
                                    image_paths=[], max_ar_tokens=48, use_prev_image=True),
                ],
            ))
        else:
            if has_real_mmvet:
                a, b = mmvet_items[(i * 2) % len(mmvet_items)], mmvet_items[(i * 2 + 1) % len(mmvet_items)]
                vqa_turns, vqa_ds = [
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt=a["question"], image_paths=[a["image_path"]],
                                    max_ar_tokens=64, expected_answer=a["answer"], use_prev_image=False),
                    InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt=f"Now inspect the second image as well: {b['question']}",
                                    image_paths=[b["image_path"]], max_ar_tokens=64, expected_answer=b["answer"], use_prev_image=False),
                ], "mmvet"
            else:
                q0, q1 = _FALLBACK_VQA_PAIRS[i % len(_FALLBACK_VQA_PAIRS)]
                vqa_turns, vqa_ds = [
                    InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt=q0, image_paths=[], max_ar_tokens=48, use_prev_image=False),
                    InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt=q1, image_paths=[], max_ar_tokens=48, use_prev_image=False),
                ], src_tag
            sessions.append(InterleavedSession(
                session_id=f"ivlu_vqa2_{i:03d}", quadrant="multi_image_vqa",
                source_dataset=vqa_ds, arrival_offset_s=round(t_off, 3), turns=vqa_turns,
            ))

    span_s = round(max((float(s.arrival_offset_s) for s in sessions), default=0.0), 3)
    w_s = round(min(20.0, span_s * 0.2), 3)
    return WorkloadSuite(
        name=f"internvlu_multiturn_n{num_sessions}_h{highres_size}", trace_source="burst_clustered_multiturn_v2",
        base_qps=offered_qps, sessions=sessions, schema="morphserve.interleaved_bench.v2",
        warmup_s=w_s, steady_s=round(max(0.0, span_s - w_s), 3), cooldown_s=0.0, arrival_duration_s=span_s,
    )


def _detect_gpu_total_gib(default_gib: float = 40.0) -> float:
    try:
        import torch

        if torch.cuda.is_available() and (tot_b := int(getattr(torch.cuda.get_device_properties(0), "total_memory", 0))) > 0:
            return round(float(tot_b) / float(1024**3), 4)
    except Exception:
        pass
    return float(default_gib)


def compute_internvlu_memory_quota_overrides(
    policy_name: str, num_gpus: int, vendor_dir: Path | str, *, constrained_gib: float = 12.0, total_gpu_gib: float | None = 40.0
) -> tuple[dict[str, Any], dict[str, float]]:
    """Compute honest per-GPU `12 GiB` quota overrides via public `WorkerBudgetPlanner`."""
    eff_total = _detect_gpu_total_gib(40.0) if total_gpu_gib is None else float(total_gpu_gib)
    return WorkerBudgetPlanner.compute_internvlu_quota_overrides(
        policy_name=str(policy_name), num_gpus=int(num_gpus), vendor_dir=str(vendor_dir),
        constrained_gib=float(constrained_gib), total_gpu_gib=float(eff_total),
    )


def verify_internvlu_memory_quota(
    run_result: dict[str, Any], policy: EnginePolicyConfig, *, constrained_gib: float = 12.0
) -> dict[str, Any]:
    """Audit observed `PyTorch peak_reserved_mib + TriPool-VMM physical_pool_mib <= quota_limit_mib` via `WorkerBudgetPlanner`."""
    return WorkerBudgetPlanner.verify_internvlu_memory_quota(run_result=run_result, policy=policy, constrained_gib=float(constrained_gib))


def _think_time_overrides(smoke_1gpu: bool) -> dict[str, Any]:
    return (
        {"inter_turn_think_s_range": (0.0, 0.0), "think_time_dist": "constant", "think_time_median_s": 0.0, "think_time_sigma": 0.0}
        if smoke_1gpu
        else {"inter_turn_think_s_range": (1.0, 8.0), "think_time_dist": "lognormal", "think_time_median_s": 3.0, "think_time_sigma": 0.75}
    )


def _load_optional_trace_deltas(bench_root: Path | None) -> tuple[list[float] | None, list[float] | None]:
    if bench_root is None or not Path(bench_root).is_dir():
        return None, None
    src = resolve_sources_dir(bench_root)
    bg, gt = src / "burstgpt_1_sample.csv", src / "gentd26_lora_request_trace.csv"
    if not (bg.is_file() and gt.is_file()):
        return None, None
    try:
        return load_burstgpt_interarrivals(bg), load_gentd26_interarrivals(gt)
    except Exception:
        return None, None


def _build_windowed_internvlu_suite(
    base_suite: WorkloadSuite, *, offered_qps: float, bench_root: Path | None,
    arrival_duration_s: float = DEFAULT_INTERNVLU_ARRIVAL_DURATION_S, warmup_s: float = DEFAULT_INTERNVLU_WARMUP_S,
    steady_s: float = DEFAULT_INTERNVLU_STEADY_S, cooldown_s: float = DEFAULT_INTERNVLU_COOLDOWN_S,
    min_sessions: int = 48, min_steady_sessions: int = 0,
) -> WorkloadSuite:
    burst_d, gentd_d = _load_optional_trace_deltas(bench_root)
    kwargs: dict[str, Any] = {
        "arrival_duration_s": float(arrival_duration_s), "min_sessions": max(1, int(min_sessions)),
        "min_steady_sessions": max(0, int(min_steady_sessions)), "warmup_s": float(warmup_s), "steady_s": float(steady_s),
    }
    if "cooldown_s" in inspect.signature(build_time_window_suite).parameters:
        kwargs["cooldown_s"] = float(cooldown_s)
    return build_time_window_suite(base_suite, float(offered_qps), burst_d, gentd_d, **kwargs)


def _build_internvlu_parity_slice(base_suite: WorkloadSuite, *, smoke_1gpu: bool, bench_root: Path | None) -> WorkloadSuite:
    if smoke_1gpu:
        return WorkloadSuite(
            name="internvlu_multiturn_parity_4", trace_source="deterministic", base_qps=0.5,
            sessions=base_suite.sessions[:4], schema="morphserve.interleaved_bench.v2",
            warmup_s=0.0, steady_s=0.0, arrival_duration_s=0.0,
        )
    by_quad: dict[str, list[InterleavedSession]] = {"interleaved_co_creation": [], "multiturn_edit": [], "multi_image_vqa": []}
    for s in base_suite.sessions:
        if s.quadrant in by_quad and len(by_quad[s.quadrant]) < 4:
            by_quad[s.quadrant].append(s)
    _, geneval_prompts = _load_optional_bench_prompts(bench_root)
    cot_pool = geneval_prompts or list(_FALLBACK_IMG_PROMPTS[:4])
    cot_sessions = [
        InterleavedSession(
            session_id=f"ivlu_vcot_{idx:03d}", quadrant="visual_cot_highres",
            source_dataset="geneval" if geneval_prompts else "internvlu_multiturn_fallback", arrival_offset_s=0.0,
            turns=[
                InterleavedTurn(turn_idx=0, modality_plan="cot_then_dit", prompt=cot_pool[idx % len(cot_pool)], image_paths=[],
                                height=(1024 if idx % 2 == 1 else 512), width=(1024 if idx % 2 == 1 else 512),
                                dit_steps=16, max_ar_tokens=48, use_prev_image=False),
                InterleavedTurn(turn_idx=1, modality_plan="ar_only", prompt=POST_DIT_INSPECT_PROMPT, image_paths=[],
                                max_ar_tokens=48, use_prev_image=True),
            ],
        )
        for idx in range(4)
    ]
    picked = [
        s for q_idx in range(4)
        for s in ([by_quad[qn][q_idx] for qn in ("interleaved_co_creation", "multiturn_edit", "multi_image_vqa") if q_idx < len(by_quad[qn])] + [cot_sessions[q_idx]])
    ]
    reindexed = [
        InterleavedSession(session_id=s.session_id, quadrant=s.quadrant, source_dataset=s.source_dataset,
                           arrival_offset_s=round(float(idx) * 2.0, 3), turns=list(s.turns), phase_label=s.phase_label)
        for idx, s in enumerate(picked)
    ]
    return WorkloadSuite(
        name=f"internvlu_multiturn_parity_{len(reindexed)}", trace_source="deterministic", base_qps=0.25,
        sessions=reindexed, schema="morphserve.interleaved_bench.v2", warmup_s=0.0, steady_s=0.0, arrival_duration_s=0.0,
    )


def run_internvlu_generality_validation(
    model_dir: Path,
    vendor_dir: Path,
    output_dir: Path,
    num_gpus: int = 8,
    num_sessions: int = 48,
    offered_qps: float = 1.6,
    constrained_gib: float = 12.0,
    total_gpu_gib: float | None = None,
    smoke_1gpu: bool = False,
    bench_root: Path | None = None,
    arrival_duration_s: float = DEFAULT_INTERNVLU_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_INTERNVLU_WARMUP_S,
    steady_s: float = DEFAULT_INTERNVLU_STEADY_S,
    cooldown_s: float = DEFAULT_INTERNVLU_COOLDOWN_S,
    min_steady_sessions: int = 0,
    policies: tuple[str, ...] | None = None,
    *,
    engine_factory: Callable[..., Any] | None = None,
    fleet_factory: Callable[[EnginePolicyConfig], Any] | None = None,
) -> dict[str, Any]:
    """Drive `InternVL-U` (`bridge_mllm_dit`) across Regime A (40GB non-regression check) & Regime B (12 GiB quota)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_base = local_tmp_base()
    eff_total_gib = _detect_gpu_total_gib(40.0) if total_gpu_gib is None else float(total_gpu_gib)
    eff_bench_root = Path(bench_root) if (bench_root is not None and Path(bench_root).is_dir()) else output_dir
    if smoke_1gpu:
        num_gpus, num_sessions = 1, min(int(num_sessions), 4)

    base_a = build_internvlu_suite(num_sessions=num_sessions if smoke_1gpu else max(40, int(num_sessions)), offered_qps=offered_qps, highres_size=1024, bench_root=bench_root)
    suite_a = base_a if smoke_1gpu else _build_windowed_internvlu_suite(
        base_a, offered_qps=offered_qps, bench_root=bench_root, arrival_duration_s=arrival_duration_s,
        warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s, min_sessions=max(40, int(num_sessions)), min_steady_sessions=min_steady_sessions,
    )
    eff_steady_a_s = float(suite_a.steady_s) if smoke_1gpu else effective_steady_window_s(suite_a)
    parity_slice = _build_internvlu_parity_slice(base_a, smoke_1gpu=smoke_1gpu, bench_root=bench_root)
    parity_opts = RunWindowOptions(
        inter_turn_think_s_range=(0.0, 0.0), think_time_dist="constant", think_time_median_s=0.0,
        think_time_sigma=0.0, steady_window_mode="session_trim", steady_state_trim_frac=0.0,
    )
    runner = BenchmarkRunner(
        model_dir=model_dir, bench_root=eff_bench_root, tmp_root_base=tmp_base,
        engine_factory=engine_factory, fleet_factory=fleet_factory,
    )
    think_ov = _think_time_overrides(smoke_1gpu)

    if policies:
        invalid = [p for p in policies if not is_valid_policy_name(p)]
        if invalid:
            raise ValueError(f"Unsupported policy preset(s): {invalid}; selectable={SELECTABLE_POLICIES}")

    # Regime A: 40 GiB unconstrained non-regression / overhead check
    regime_a_policies = tuple(policies) if policies else (
        ("morphserve", "monolithic_dp") if (smoke_1gpu or num_gpus < 2) else ("morphserve", "monolithic_dp", "static_nccl_fission", "prism_tetriserve_coloc")
    )
    regime_a_results: list[dict[str, Any]] = []
    parity_outcomes: dict[str, list[dict[str, Any]]] = {}
    eff_cool_a = float(getattr(suite_a, "cooldown_s", 0.0 if smoke_1gpu else cooldown_s))
    for pol_name in regime_a_policies:
        cfg = EnginePolicyConfig.from_preset(
            pol_name, num_gpus=num_gpus, model_family="internvl_u", vendor_dir=str(vendor_dir),
            steady_window_mode="session_trim" if smoke_1gpu else "time",
            warmup_window_s=float(suite_a.warmup_s), steady_window_s=eff_steady_a_s, cooldown_s=eff_cool_a, **think_ov,
        )
        with runner.session(cfg, tmp_tag=f"ms_ivlu_a_{pol_name}") as sess:
            if smoke_1gpu:
                p_rep, d = sess.run_compact(
                    parity_slice, target_qps=0.5, save_outputs_dir=tmp_base / f"ivlu_parity_{pol_name}",
                    run_options=parity_opts, include_failed_sessions=True, attach_init_shmem=False,
                )
                d["regime"] = "smoke_1gpu_parity"
                regime_a_results.append(d)
                parity_outcomes[pol_name] = list(p_rep.sessions)
            else:
                _, d = sess.run_compact(
                    suite_a, target_qps=offered_qps,
                    run_options=RunWindowOptions(steady_window_mode="time", warmup_window_s=float(suite_a.warmup_s), steady_window_s=eff_steady_a_s, cooldown_s=eff_cool_a),
                    include_failed_sessions=True, attach_init_shmem=False,
                )
                d.update({"regime": "regime_a_40gb_unconstrained_overhead_check", "effective_steady_window_s": eff_steady_a_s})
                regime_a_results.append(d)
                if pol_name in ("morphserve", "monolithic_dp"):
                    p_rep = sess.run_suite(parity_slice, target_qps=0.25, save_outputs_dir=tmp_base / f"ivlu_parity_{pol_name}", run_options=parity_opts)
                    parity_outcomes[pol_name] = list(p_rep.sessions)

    # Regime B: Strict 12 GiB Per-GPU Quota
    regime_b_qps = 0.5 if smoke_1gpu else round(offered_qps * 0.75, 2)
    b_sessions = 2 if smoke_1gpu else max(40, int(num_sessions))
    base_b = build_internvlu_suite(num_sessions=b_sessions, offered_qps=regime_b_qps, highres_size=1024, bench_root=bench_root)
    suite_b = base_b if smoke_1gpu else _build_windowed_internvlu_suite(
        base_b, offered_qps=regime_b_qps, bench_root=bench_root, arrival_duration_s=arrival_duration_s,
        warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s, min_sessions=b_sessions, min_steady_sessions=min_steady_sessions,
    )
    eff_steady_b_s = float(suite_b.steady_s) if smoke_1gpu else effective_steady_window_s(suite_b)
    eff_cool_b = float(getattr(suite_b, "cooldown_s", 0.0 if smoke_1gpu else cooldown_s))
    regime_b_policies = tuple(policies) if policies else (
        ("morphserve", "monolithic_dp") if smoke_1gpu else (
            ("morphserve", "monolithic_dp", "naive_host_offload") if num_gpus < 2
            else ("morphserve", "monolithic_dp", "static_nccl_fission", "prism_tetriserve_coloc", "graceful_admission_coloc", "naive_host_offload")
        )
    )
    regime_b_results: list[dict[str, Any]] = []
    morphserve_quota_ok = False
    run_opts_b = None if smoke_1gpu else RunWindowOptions(
        steady_window_mode="time", warmup_window_s=float(suite_b.warmup_s), steady_window_s=eff_steady_b_s, cooldown_s=eff_cool_b
    )
    for pol_name in regime_b_policies:
        overrides, budget_plan = compute_internvlu_memory_quota_overrides(
            pol_name, num_gpus=num_gpus, vendor_dir=vendor_dir, constrained_gib=constrained_gib, total_gpu_gib=eff_total_gib
        )
        overrides.update({
            **think_ov, "steady_window_mode": "session_trim" if smoke_1gpu else "time",
            "warmup_window_s": float(suite_b.warmup_s), "steady_window_s": eff_steady_b_s, "cooldown_s": eff_cool_b,
        })
        cfg = EnginePolicyConfig.from_preset(pol_name, num_gpus=num_gpus, **overrides)
        with runner.session(cfg, tmp_tag=f"ms_ivlu_b_{pol_name}") as sess:
            rep, d = sess.run_compact(suite_b, target_qps=regime_b_qps, run_options=run_opts_b, include_failed_sessions=True, attach_init_shmem=False)
            d.update({
                "peak_pytorch_reserved_mib": round(float(rep.peak_pytorch_reserved_mib), 2),
                "vmm_physical_pool_mib": round(float(rep.vmm_physical_pool_mib), 2),
                "regime": f"regime_b_{int(constrained_gib)}gib_capped",
                "effective_steady_window_s": eff_steady_b_s, "quota_budget_plan": budget_plan,
            })
            audit = verify_internvlu_memory_quota(d, cfg, constrained_gib=constrained_gib)
            d["memory_quota_audit"] = audit
            if pol_name == "morphserve":
                morphserve_quota_ok = bool(
                    audit["within_quota"] and int(d.get("oom_sessions", 0)) == 0 and int(d.get("error_sessions", 0)) == 0
                    and int(d.get("completed_sessions", 0)) == int(d.get("total_sessions", 0))
                )
            regime_b_results.append(d)

    regime_a_ms = next((r for r in regime_a_results if r.get("policy_name") == "morphserve"), None)
    regime_a_mono = next((r for r in regime_a_results if r.get("policy_name") == "monolithic_dp"), None)
    regime_a_overhead_pct: float | None = None
    if regime_a_ms is not None and regime_a_mono is not None:
        mono_jct = float(regime_a_mono.get("active_jct_p50_ms") or regime_a_mono.get("session_e2e_p50_ms") or 0.0)
        ms_jct = float(regime_a_ms.get("active_jct_p50_ms") or regime_a_ms.get("session_e2e_p50_ms") or 0.0)
        if mono_jct > 0.0:
            regime_a_overhead_pct = round(100.0 * (ms_jct - mono_jct) / mono_jct, 2)

    regime_a_ms_ok = bool(
        regime_a_ms is not None and int(regime_a_ms.get("oom_sessions", 0)) == 0 and int(regime_a_ms.get("error_sessions", 0)) == 0
        and int(regime_a_ms.get("completed_sessions", 0)) == int(regime_a_ms.get("total_sessions", 0))
    )
    parity = ExactnessEvaluator(bench_root=eff_bench_root).evaluate_parity_and_quality(
        parity_slice.sessions, parity_outcomes.get("monolithic_dp", []), parity_outcomes.get("morphserve", []), bench_root=eff_bench_root
    )
    parity["parity_sessions_spec"] = [
        {"session_id": s.session_id, "quadrant": s.quadrant, "num_turns": len(s.turns), "turn_plans": [t.modality_plan for t in s.turns]}
        for s in parity_slice.sessions
    ]
    for pol_clean in ("morphserve", "monolithic_dp"):
        shutil.rmtree(tmp_base / f"ivlu_parity_{pol_clean}", ignore_errors=True)

    report = {
        "schema": "morphserve.osdi27.m24_internvlu.v5",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": num_gpus, "constrained_quota_gib": constrained_gib,
        "steady_window_config": {
            "arrival_duration_s": float(arrival_duration_s), "warmup_s": float(warmup_s),
            "steady_s": float(steady_s), "cooldown_s": float(cooldown_s),
            "regime_a_effective_steady_s": eff_steady_a_s, "regime_b_effective_steady_s": eff_steady_b_s,
            "regime_a_sessions": len(suite_a.sessions), "regime_b_sessions": len(suite_b.sessions),
        },
        "regime_a_framing": "unconstrained_40gb_non_regression_overhead_check",
        "regime_a_morphserve_vs_monolithic_p50_overhead_pct": regime_a_overhead_pct,
        "think_time_config": think_ov, "bench_root_used": str(bench_root) if bench_root is not None else None,
        "morphserve_12gib_quota_verified": morphserve_quota_ok, "regime_a_morphserve_ok": regime_a_ms_ok,
        "regime_a_40gb_burst": regime_a_results, "regime_b_memory_capped": regime_b_results,
        "lossless_parity": parity,
        "status": "ok" if (parity["lossless_pass"] and regime_a_ms_ok and morphserve_quota_ok) else "check_failed",
    }
    write_json_report(output_dir / "m24-internvlu-report.json", report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MorphServe Unified InternVL-U Dual-Regime Multi-Turn Benchmark")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--vendor-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bench-root", type=Path, default=None)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--num-sessions", type=int, default=48)
    parser.add_argument("--qps", type=float, default=1.6)
    parser.add_argument("--constrained-gib", type=float, default=12.0)
    parser.add_argument("--total-gpu-gib", type=float, default=None)
    parser.add_argument("--arrival-duration-s", type=float, default=DEFAULT_INTERNVLU_ARRIVAL_DURATION_S)
    parser.add_argument("--warmup-s", type=float, default=DEFAULT_INTERNVLU_WARMUP_S)
    parser.add_argument("--steady-s", type=float, default=DEFAULT_INTERNVLU_STEADY_S)
    parser.add_argument("--cooldown-s", type=float, default=DEFAULT_INTERNVLU_COOLDOWN_S)
    parser.add_argument("--min-steady-sessions", type=int, default=0)
    parser.add_argument(
        "--policies",
        type=str,
        default=None,
        help=(
            "Comma-separated policy presets (e.g., morphserve,monolithic_dp,static_nccl_fission,"
            "static_nccl_fission_kvswap,prism_tetriserve_coloc,graceful_admission_coloc,naive_host_offload). "
            f"Selectable: {','.join(SELECTABLE_POLICIES)}"
        ),
    )
    parser.add_argument("--smoke-1gpu", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rep = run_internvlu_generality_validation(
        model_dir=args.model_dir, vendor_dir=args.vendor_dir, output_dir=args.output_dir,
        num_gpus=args.num_gpus, num_sessions=args.num_sessions, offered_qps=args.qps,
        constrained_gib=args.constrained_gib, total_gpu_gib=args.total_gpu_gib, smoke_1gpu=args.smoke_1gpu,
        bench_root=args.bench_root, arrival_duration_s=args.arrival_duration_s, warmup_s=args.warmup_s,
        steady_s=args.steady_s, cooldown_s=args.cooldown_s, min_steady_sessions=args.min_steady_sessions,
        policies=tuple(parse_csv_strings(args.policies)) if args.policies else None,
    )
    return 0 if rep.get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
