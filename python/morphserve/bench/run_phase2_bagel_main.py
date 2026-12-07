"""Phase-2 Milestone M2.3: 8xA100 BAGEL-7B-MoT Interleaved-Bench v2 Time-Windowed Evaluation, Phase-Shift, Think-Time Sweep & Two-Tier Accuracy."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable

from morphserve.bench.exactness import ExactnessEvaluator
from morphserve.bench.harness import (
    BenchmarkRunner,
    SuiteRunSpec,
    compute_phase_breakdown,
    compute_sustainable_qps_summary,
    effective_steady_window_s,
    load_main_mix_suite,
    local_tmp_base,
    parse_csv_floats,
    parse_csv_strings,
    resolve_sources_dir,
    write_json_report,
)
from morphserve.bench.interleaved_bench import (
    InterleavedSession,
    InterleavedTurn,
    WorkloadSuite,
    build_m3_active_accuracy_suite,
    build_online_phase_shift_suite,
    load_burstgpt_interarrivals,
    load_gentd26_interarrivals,
)
from morphserve.engine.config import (
    EnginePolicyConfig,
    MAIN_QPS_POLICIES,
    RunWindowOptions,
    SELECTABLE_POLICIES,
    WorkerBudgetPlanner,
    build_ablation_configs,
    is_valid_policy_name,
)
from morphserve.engine.workload import build_time_window_suite, compute_arrival_cv, hamilton_apportion

DEFAULT_MAIN_SESSIONS = 96
DEFAULT_ABLATION_SESSIONS = 80
DEFAULT_SKEW_SESSIONS = 80
DEFAULT_ARRIVAL_DURATION_S = 240.0
DEFAULT_WARMUP_S = 60.0
DEFAULT_STEADY_S = 150.0
DEFAULT_COOLDOWN_S = 30.0
DEFAULT_MIN_SESSIONS = 40

DEFAULT_SUITE_A_QPS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.80, 1.10)
DEFAULT_LOWQPS_POINTS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.40, 0.80)
DEFAULT_THINK_TIME_POLICIES = (*MAIN_QPS_POLICIES, "morphserve_kv_recompute")
DEFAULT_THINK_TIMES_S = (0.0, 5.0, 15.0, 30.0)
DEFAULT_PHASE_SHIFT_POLICIES = (*MAIN_QPS_POLICIES, "static_2und_6gen", "static_6und_2gen")
SINGLE_POINT_REFERENCE_POLICIES = ("twostage_shm", "naive_host_offload")


def stratify_suite(suite: WorkloadSuite, max_sessions: int) -> WorkloadSuite:
    """Select a deterministic, quadrant-balanced slice of `suite` preserving arrival ordering."""
    if max_sessions <= 0 or len(suite.sessions) <= max_sessions:
        return suite
    by_quad: dict[str, list[InterleavedSession]] = defaultdict(list)
    for s in suite.sessions:
        by_quad[s.quadrant].append(s)
    counts = hamilton_apportion(int(max_sessions), {q: float(len(items)) for q, items in sorted(by_quad.items())})
    picked = [s for q, items in sorted(by_quad.items()) for s in items[: counts.get(q, 0)]]
    picked.sort(key=lambda s: (s.arrival_offset_s, s.session_id))
    return WorkloadSuite(
        name=f"{suite.name}_n{len(picked)}", trace_source=suite.trace_source,
        base_qps=suite.base_qps, sessions=picked, schema=suite.schema,
    )


def scale_suite_sessions(suite: WorkloadSuite, target_sessions: int) -> WorkloadSuite:
    """Align `suite` to `target_sessions`, downsampling or cyclically expanding by quadrant."""
    target, n_base = int(target_sessions), len(suite.sessions)
    if target <= 0 or n_base == 0 or target == n_base:
        return suite
    if target < n_base:
        return stratify_suite(suite, max_sessions=target)

    ordered = sorted(suite.sessions, key=lambda s: (float(s.arrival_offset_s), s.session_id))
    t_min, t_max = float(ordered[0].arrival_offset_s), float(ordered[-1].arrival_offset_s)
    span_s = max(0.0, t_max - t_min)
    mean_step_s = max(0.5, span_s / float(max(1, n_base - 1))) if n_base > 1 else 1.0
    cycle_span_s = span_s + mean_step_s
    full_cycles, rem = divmod(target, n_base)

    def _clone(src: InterleavedSession, sid: str, offset_s: float) -> InterleavedSession:
        return InterleavedSession(
            session_id=sid, quadrant=src.quadrant, source_dataset=src.source_dataset,
            arrival_offset_s=round(offset_s, 4),
            turns=[InterleavedTurn(**asdict(t)) for t in src.turns], phase_label=src.phase_label,
        )

    expanded = [
        _clone(src, src.session_id if rep == 0 else f"{src.session_id}_r{rep}", float(src.arrival_offset_s) + rep * cycle_span_s)
        for rep in range(full_cycles)
        for src in ordered
    ]
    if rem > 0:
        tail_slice = stratify_suite(
            WorkloadSuite(name=suite.name, trace_source=suite.trace_source, base_qps=suite.base_qps, sessions=ordered, schema=suite.schema),
            max_sessions=rem,
        ).sessions
        tail_start_s = full_cycles * cycle_span_s + t_min
        expanded.extend(
            _clone(src, f"{src.session_id}_r{full_cycles}", tail_start_s + idx_t * mean_step_s)
            for idx_t, src in enumerate(tail_slice)
        )
    expanded.sort(key=lambda s: (s.arrival_offset_s, s.session_id))
    return WorkloadSuite(
        name=f"{suite.name}_n{len(expanded)}", trace_source=suite.trace_source,
        base_qps=suite.base_qps, sessions=expanded, schema=suite.schema,
    )


def _v2_time_window_policy_overrides(
    *,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    think_range: tuple[float, float] = (2.0, 25.0),
    think_dist: str = "lognormal",
    think_median_s: float = 6.0,
    think_sigma: float = 0.75,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
) -> dict[str, Any]:
    ov: dict[str, Any] = {
        "inter_turn_think_s_range": think_range,
        "think_time_dist": think_dist,
        "think_time_median_s": float(think_median_s),
        "think_time_sigma": float(think_sigma),
        "ar_tpot_slo_mode": "turn_p95",
        "steady_window_mode": "time",
        "warmup_window_s": float(warmup_s),
        "steady_window_s": float(steady_s),
        "cooldown_s": float(cooldown_s),
    }
    if slo_scale_k is not None:
        ov["slo_scale_k"] = float(slo_scale_k)
    if dit_slo_scale_k is not None:
        ov["dit_slo_scale_k"] = float(dit_slo_scale_k)
    return ov


def _policy_with_optional_bagel_quota(
    preset: str, *, num_gpus: int, base_ov: dict[str, Any], gpu_memory_quota_mib: float | None = None
) -> tuple[EnginePolicyConfig, dict[str, float] | None]:
    ov, budget = dict(base_ov), None
    if gpu_memory_quota_mib is not None and float(gpu_memory_quota_mib) > 0.0:
        q_ov, budget = WorkerBudgetPlanner.compute_bagel_quota_overrides(
            preset, num_gpus=num_gpus, constrained_gib=float(gpu_memory_quota_mib) / 1024.0
        )
        ov.update(q_ov)
    return EnginePolicyConfig.from_preset(preset, num_gpus=num_gpus, **ov), budget


def _load_dual_traces(bench_root: Path) -> tuple[list[float], list[float]]:
    src = resolve_sources_dir(bench_root)
    return (
        load_burstgpt_interarrivals(src / "burstgpt_1_sample.csv"),
        load_gentd26_interarrivals(src / "gentd26_lora_request_trace.csv"),
    )


def _window_run_opts(suite: WorkloadSuite, **extra: Any) -> RunWindowOptions:
    filtered = {k: v for k, v in extra.items() if v is not None}
    return RunWindowOptions(
        steady_window_mode="time",
        warmup_window_s=float(suite.warmup_s),
        steady_window_s=effective_steady_window_s(suite),
        cooldown_s=float(suite.cooldown_s),
        **filtered,
    )


def _attach_arrival_cv_telemetry(compact: dict[str, Any], suite: WorkloadSuite) -> None:
    """Populate `actual_arrival_cv` and `steady_arrival_cv` from suite offsets if absent from `ClusterRunReport`."""
    all_offsets = [float(s.arrival_offset_s) for s in suite.sessions]
    if compact.get("actual_arrival_cv") is None:
        compact["actual_arrival_cv"] = round(compute_arrival_cv(all_offsets), 4)
    if compact.get("steady_arrival_cv") is None:
        ws_s = max(0.0, float(compact.get("steady_window_start_s", suite.warmup_s)))
        we_s = float(compact.get("steady_window_end_s", ws_s + effective_steady_window_s(suite)))
        if we_s > ws_s + 1e-6:
            steady_offsets = [t for t in all_offsets if (ws_s - 1e-9) <= t <= (we_s + 1e-9)]
        else:
            steady_offsets = list(all_offsets)
        compact["steady_arrival_cv"] = round(compute_arrival_cv(steady_offsets), 4)


def _engine_factory_with_vae_bs(
    base_factory: Callable[..., Any] | None,
    vae_batch_size: int,
) -> Callable[..., Any] | None:
    """Wrap `engine_factory` to configure `vae_batch_size > 1` while leaving default `b=1` 100% untouched."""
    eff_bs = max(1, int(vae_batch_size))
    if eff_bs <= 1:
        return base_factory

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if base_factory is not None:
            eng = base_factory(*args, **kwargs)
            setattr(eng, "vae_batch_size", eff_bs)
            return eng
        from morphserve.engine import MorphServeClusterEngine

        return MorphServeClusterEngine(*args, vae_batch_size=eff_bs, **kwargs)

    return _wrapped


def _attach_quota_verification(
    compact: dict[str, Any], policy: EnginePolicyConfig, quota_mib: float | None, budget: dict[str, float] | None = None
) -> None:
    if quota_mib is not None and float(quota_mib) > 0.0:
        if budget is not None:
            compact["quota_budget"] = budget
        compact["quota_verification"] = WorkerBudgetPlanner.verify_bagel_memory_quota(
            compact, policy, constrained_gib=float(quota_mib) / 1024.0
        )


def _run_qps_sweep_policies(
    runner: BenchmarkRunner,
    suites_by_qps: dict[float, WorkloadSuite],
    qps_points: tuple[float, ...],
    policies: tuple[str, ...],
    *,
    num_gpus: int,
    base_ov: dict[str, Any],
    gpu_memory_quota_mib: float | None,
    tmp_prefix: str,
    log_tag: str,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for preset in policies:
        policy, q_budget = _policy_with_optional_bagel_quota(
            preset, num_gpus=num_gpus, base_ov=base_ov, gpu_memory_quota_mib=gpu_memory_quota_mib
        )
        specs = [
            SuiteRunSpec(
                suite=suites_by_qps[float(q)],
                target_qps=float(q),
                run_options=_window_run_opts(
                    suites_by_qps[float(q)], slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k
                ),
            )
            for q in qps_points
        ]

        def _on_res(
            spec: SuiteRunSpec, rep: Any, compact: dict[str, Any],
            _p: str = preset, _pol: EnginePolicyConfig = policy, _qb: dict[str, float] | None = q_budget,
        ) -> None:
            _attach_quota_verification(compact, _pol, gpu_memory_quota_mib, _qb)
            _attach_arrival_cv_telemetry(compact, spec.suite)
            errs = compact.get("error_samples") or ()
            print(
                f"[{log_tag}] policy={_p} n={len(spec.suite.sessions)} qps={spec.target_qps} "
                f"actual_qps={rep.actual_steady_arrival_qps:.3f} arr_cv={float(compact.get('actual_arrival_cv', 0.0)):.3f} "
                f"steady_cv={float(compact.get('steady_arrival_cv', 0.0)):.3f} turn_slo={rep.steady_turn_slo_attainment_pct}% "
                f"turn_gp={rep.steady_turn_slo_goodput_rps:.3f} sess_slo={rep.joint_slo_attainment_pct}% "
                f"steady_surv={rep.steady_state_survival_pct}% active_jct_p95={rep.active_jct_p95_ms}ms "
                f"ar_tpot_p95={rep.ar_tpot_p95_ms}ms dit_p95={rep.dit_turn_p95_ms}ms "
                f"peak_nvml={rep.peak_nvml_used_mib}MiB stray_pids={getattr(rep, 'nvml_max_stray_pid_count', 0)} "
                f"morph={rep.path_b_morphs} local_hot={rep.path_b_local_hot} reloads={getattr(rep, 'transient_expert_reloads', 0)} "
                f"swaps={rep.kv_host_swap_outs} steady_oom={rep.steady_oom_sessions} oom={rep.oom_sessions} "
                f"rej={getattr(rep, 'rejected_sessions', 0)} err={rep.error_sessions}"
                + (f" sample_err={errs[0]!r}" if errs else ""),
                flush=True,
            )

        results.extend(runner.run_policy_sweep(
            policy, specs, tmp_tag=f"{tmp_prefix}_{preset}", max_error_samples=5, include_cdf_outcomes=True, on_result=_on_res
        ))
    return results


def _load_or_build_phase_shift_suite(
    bench_root: Path, burst_deltas: list[float], gentd_deltas: list[float], *, target_qps: float = 0.80, phase_duration_s: float = 120.0
) -> WorkloadSuite:
    ps_path = bench_root / "suites/phase_shift_360s.json"
    if ps_path.is_file():
        loaded = WorkloadSuite.load_json(ps_path)
        if abs(float(loaded.base_qps) - float(target_qps)) < 1e-6 and abs(float(loaded.arrival_duration_s) - 3.0 * float(phase_duration_s)) < 1.0:
            return loaded
    pools: dict[str, list[InterleavedSession]] = defaultdict(list)
    for s in load_main_mix_suite(bench_root).sessions:
        pools[s.quadrant].append(s)
    return build_online_phase_shift_suite(dict(pools), burst_deltas, gentd_deltas, phase_duration_s=phase_duration_s, target_qps=target_qps, seed=2026)


def run_suite_a_qps_and_ablations(
    model_dir: Path,
    bench_root: Path,
    output_dir: Path,
    num_gpus: int = 8,
    max_sessions: int | None = None,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    min_steady_sessions: int = 0,
    arrival_duration_s: float = DEFAULT_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    qps_points: tuple[float, ...] = DEFAULT_SUITE_A_QPS,
    ablation_qps: float = 1.10,
    policies: tuple[str, ...] = MAIN_QPS_POLICIES,
    gpu_memory_quota_mib: float | None = None,
    skip_ablations: bool = False,
    ablations_only: bool = False,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float | None = None,
    arrival_seed: int = 2026,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
    vae_batch_size: int = 1,
    *,
    engine_factory: Callable[..., Any] | None = None,
    fleet_factory: Callable[[EnginePolicyConfig], Any] | None = None,
) -> dict[str, Any]:
    """Suite A (1x8 GPUs): Interleaved-Bench v2 240s time-windowed QPS sweep + LOO M1-M4 ablations & refs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    eff_vae_bs = max(1, int(vae_batch_size))
    raw_main = load_main_mix_suite(bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root) if arrival_pattern == "dual_trace" else (None, None)

    def _build_q(q: float) -> WorkloadSuite:
        return build_time_window_suite(
            raw_main, float(q), burst_deltas, gentd_deltas,
            arrival_duration_s=arrival_duration_s, min_sessions=min_sessions, min_steady_sessions=min_steady_sessions,
            max_sessions=max_sessions, warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
            arrival_pattern=arrival_pattern, arrival_cv=arrival_cv, arrival_seed=arrival_seed,
        )

    suites_by_qps = {float(q): _build_q(float(q)) for q in qps_points}
    ablation_suite = suites_by_qps.get(float(ablation_qps)) or _build_q(float(ablation_qps))
    v2_ov = _v2_time_window_policy_overrides(
        warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
        slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
    )
    runner = BenchmarkRunner(
        model_dir=model_dir, bench_root=bench_root, tmp_root_base=local_tmp_base(),
        engine_factory=_engine_factory_with_vae_bs(engine_factory, eff_vae_bs), fleet_factory=fleet_factory,
    )
    qps_sweep_results: list[dict[str, Any]] = []
    if not ablations_only:
        qps_sweep_results = _run_qps_sweep_policies(
            runner, suites_by_qps, qps_points, policies, num_gpus=num_gpus, base_ov=v2_ov,
            gpu_memory_quota_mib=gpu_memory_quota_mib, tmp_prefix="ms_m23a", log_tag="M2.3-QPS-v2",
            slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
        )

    ablation_results: list[dict[str, Any]] = []
    if (not skip_ablations) or ablations_only:
        ab_ov = _v2_time_window_policy_overrides(
            warmup_s=float(ablation_suite.warmup_s), steady_s=effective_steady_window_s(ablation_suite),
            cooldown_s=float(ablation_suite.cooldown_s), slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
        )
        ab_run_opts = _window_run_opts(ablation_suite, slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k)
        ab_specs: list[tuple[str, EnginePolicyConfig]] = list(build_ablation_configs(num_gpus=num_gpus, **ab_ov))
        seen = {name for name, _ in ab_specs}
        for ref_preset in SINGLE_POINT_REFERENCE_POLICIES:
            if ref_preset not in seen:
                ab_specs.append((ref_preset, EnginePolicyConfig.from_preset(ref_preset, num_gpus=num_gpus, **ab_ov)))
        if gpu_memory_quota_mib is not None and float(gpu_memory_quota_mib) > 0.0:
            ab_specs = [
                (
                    ab_name,
                    ab_cfg.with_overrides(**WorkerBudgetPlanner.compute_bagel_quota_overrides(
                        "morphserve" if (ab_cfg.use_tripool_vmm and ab_cfg.use_expert_pager) else ("prism_tetriserve_coloc" if ab_cfg.kv_vmm_only else ab_cfg.policy_name),
                        num_gpus=num_gpus, constrained_gib=float(gpu_memory_quota_mib) / 1024.0,
                    )[0]),
                )
                for ab_name, ab_cfg in ab_specs
            ]

        for ab_name, ab_cfg in ab_specs:
            def _log_ab(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _n: str = ab_name, _c: EnginePolicyConfig = ab_cfg) -> None:
                _attach_quota_verification(compact, _c, gpu_memory_quota_mib)
                _attach_arrival_cv_telemetry(compact, spec.suite)
                errs = compact.get("error_samples") or ()
                print(
                    f"[M2.3-ABLATION-v2] {_n} n={len(spec.suite.sessions)} qps={ablation_qps} "
                    f"eff_tput={rep.joint_slo_goodput_rps:.3f} steady_slo={rep.joint_slo_attainment_pct}% "
                    f"steady_surv={rep.steady_state_survival_pct}% active_jct_p95={rep.active_jct_p95_ms}ms "
                    f"ar_ttft_p99={rep.ar_ttft_p99_ms}ms peak_nvml={rep.peak_nvml_used_mib}MiB "
                    f"morph={rep.path_b_morphs} local_hot={rep.path_b_local_hot} yields={rep.total_yields} "
                    f"swaps={rep.kv_host_swap_outs} steady_oom={rep.steady_oom_sessions} err={rep.error_sessions}"
                    + (f" sample_err={errs[0]!r}" if errs else ""),
                    flush=True,
                )

            ablation_results.extend(runner.run_policy_sweep(
                ab_cfg,
                [SuiteRunSpec(suite=ablation_suite, target_qps=float(ablation_qps), run_options=ab_run_opts, extra_fields={"ablation_name": ab_name})],
                tmp_tag=f"ms_m23ab_{ab_name}", max_error_samples=5, include_cdf_outcomes=False, attach_init_shmem=True, on_result=_log_ab,
            ))

    all_off_ref = next(
        (r for r in qps_sweep_results if r.get("policy_name") == "monolithic_dp" and abs(float(r.get("offered_qps", 0.0)) - ablation_qps) < 1e-6),
        None,
    )
    report = {
        "schema": "morphserve.osdi27.m23_suite_a.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": num_gpus, "steady_window_mode": "time",
        "arrival_duration_s": float(arrival_duration_s), "warmup_s": float(warmup_s),
        "steady_s": float(steady_s), "cooldown_s": float(cooldown_s),
        "min_sessions": int(min_sessions), "min_steady_sessions": int(min_steady_sessions), "max_sessions_cap": max_sessions,
        "gpu_memory_quota_mib": None if gpu_memory_quota_mib is None else float(gpu_memory_quota_mib),
        "arrival_pattern": str(arrival_pattern),
        "arrival_cv": None if arrival_cv is None else float(arrival_cv),
        "arrival_seed": int(arrival_seed),
        "slo_scale_k": None if slo_scale_k is None else float(slo_scale_k),
        "dit_slo_scale_k": None if dit_slo_scale_k is None else float(dit_slo_scale_k),
        "vae_batch_size": int(eff_vae_bs),
        "sessions_by_qps": {str(q): len(suites_by_qps[float(q)].sessions) for q in qps_points},
        "ablation_sessions_per_point": len(ablation_suite.sessions),
        "ablation_design": "leave_one_out_vs_full_morphserve",
        "single_point_references": list(SINGLE_POINT_REFERENCE_POLICIES),
        "think_time_config": {
            "dist": v2_ov["think_time_dist"], "range_s": list(v2_ov["inter_turn_think_s_range"]),
            "median_s": v2_ov["think_time_median_s"], "sigma": v2_ov["think_time_sigma"],
        },
        "qps_points": [float(q) for q in qps_points], "ablation_qps": float(ablation_qps),
        "sustainable_qps_summary": compute_sustainable_qps_summary(qps_sweep_results),
        "qps_sweep": qps_sweep_results, "ablations": ablation_results, "ablation_all_off_ref": all_off_ref,
        "status": "ok" if all(r["error_sessions"] == 0 for r in qps_sweep_results + ablation_results) else "check_failed",
    }
    print(f"wrote {write_json_report(output_dir / 'm23-suite-a-report.json', report)}", flush=True)
    return report


def run_suite_a_lowqps_and_cdf(
    model_dir: Path,
    bench_root: Path,
    output_dir: Path,
    num_gpus: int = 8,
    qps_points: tuple[float, ...] = DEFAULT_LOWQPS_POINTS,
    arrival_duration_s: float = DEFAULT_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    min_steady_sessions: int = 0,
    max_sessions: int | None = None,
    policies: tuple[str, ...] = MAIN_QPS_POLICIES,
    gpu_memory_quota_mib: float | None = None,
    merge_suite_a_report: Path | None = None,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float | None = None,
    arrival_seed: int = 2026,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
    vae_batch_size: int = 1,
    *,
    engine_factory: Callable[..., Any] | None = None,
    fleet_factory: Callable[[EnginePolicyConfig], Any] | None = None,
) -> dict[str, Any]:
    """Suite A Low-to-Knee QPS Sweep (`0.05..0.80` RPS) via time-windowed `build_time_window_suite`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    eff_vae_bs = max(1, int(vae_batch_size))
    raw_main = load_main_mix_suite(bench_root)
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root) if arrival_pattern == "dual_trace" else (None, None)
    suites_by_qps = {
        float(q): build_time_window_suite(
            raw_main, float(q), burst_deltas, gentd_deltas,
            arrival_duration_s=arrival_duration_s,
            min_sessions=int(min_sessions) if float(q) <= 0.15 else min(int(min_sessions), 40),
            min_steady_sessions=min_steady_sessions, max_sessions=max_sessions,
            warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
            arrival_pattern=arrival_pattern, arrival_cv=arrival_cv, arrival_seed=arrival_seed,
        )
        for q in qps_points
    }
    runner = BenchmarkRunner(
        model_dir=model_dir, bench_root=bench_root, tmp_root_base=local_tmp_base(),
        engine_factory=_engine_factory_with_vae_bs(engine_factory, eff_vae_bs), fleet_factory=fleet_factory,
    )
    qps_sweep_results = _run_qps_sweep_policies(
        runner, suites_by_qps, qps_points, policies, num_gpus=num_gpus,
        base_ov=_v2_time_window_policy_overrides(
            warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
            slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
        ),
        gpu_memory_quota_mib=gpu_memory_quota_mib, tmp_prefix="ms_m23low", log_tag="M2.3-LOWQPS-v2",
        slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
    )

    combined = list(qps_sweep_results)
    if merge_suite_a_report is not None and merge_suite_a_report.is_file():
        seen = {(str(r["policy_name"]), round(float(r["offered_qps"]), 3)) for r in combined}
        for old_r in json.loads(merge_suite_a_report.read_text(encoding="utf-8")).get("qps_sweep", []):
            if (str(old_r["policy_name"]), round(float(old_r["offered_qps"]), 3)) not in seen:
                combined.append(old_r)

    report = {
        "schema": "morphserve.osdi27.m23_lowqps_slo_cdf.v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary_metric": "joint_slo_attainment_pct_vs_offered_qps",
        "num_gpus": num_gpus, "steady_window_mode": "time",
        "arrival_duration_s": float(arrival_duration_s), "warmup_s": float(warmup_s),
        "steady_s": float(steady_s), "cooldown_s": float(cooldown_s), "min_sessions": int(min_sessions),
        "arrival_pattern": str(arrival_pattern),
        "arrival_cv": None if arrival_cv is None else float(arrival_cv),
        "arrival_seed": int(arrival_seed),
        "slo_scale_k": None if slo_scale_k is None else float(slo_scale_k),
        "dit_slo_scale_k": None if dit_slo_scale_k is None else float(dit_slo_scale_k),
        "vae_batch_size": int(eff_vae_bs),
        "sessions_by_qps": {str(q): len(suites_by_qps[float(q)].sessions) for q in qps_points},
        "qps_points": [float(q) for q in qps_points],
        "sustainable_qps_summary": compute_sustainable_qps_summary(combined),
        "qps_sweep": qps_sweep_results,
        "status": "ok" if all(r["error_sessions"] == 0 for r in qps_sweep_results) else "check_failed",
    }
    print(f"wrote {write_json_report(output_dir / 'm23-lowqps-slo-report.json', report)}", flush=True)
    return report


def run_think_time_sweep(
    model_dir: Path,
    bench_root: Path,
    output_dir: Path,
    num_gpus: int = 8,
    offered_qps: float = 0.60,
    think_times_s: tuple[float, ...] = DEFAULT_THINK_TIMES_S,
    arrival_duration_s: float = DEFAULT_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    min_steady_sessions: int = 0,
    max_sessions: int | None = None,
    policies: tuple[str, ...] = DEFAULT_THINK_TIME_POLICIES,
    gpu_memory_quota_mib: float | None = None,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float | None = None,
    arrival_seed: int = 2026,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
    vae_batch_size: int = 1,
    *,
    engine_factory: Callable[..., Any] | None = None,
    fleet_factory: Callable[[EnginePolicyConfig], Any] | None = None,
) -> dict[str, Any]:
    """Fixed knee-QPS sweep of constant inter-turn think times verifying KV residency & swap scaling."""
    output_dir.mkdir(parents=True, exist_ok=True)
    eff_vae_bs = max(1, int(vae_batch_size))
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root) if arrival_pattern == "dual_trace" else (None, None)
    window_suite = build_time_window_suite(
        load_main_mix_suite(bench_root), float(offered_qps), burst_deltas, gentd_deltas,
        arrival_duration_s=arrival_duration_s, min_sessions=min_sessions, min_steady_sessions=min_steady_sessions,
        max_sessions=max_sessions, warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
        arrival_pattern=arrival_pattern, arrival_cv=arrival_cv, arrival_seed=arrival_seed,
    )
    eff_steady_s = effective_steady_window_s(window_suite)
    runner = BenchmarkRunner(
        model_dir=model_dir, bench_root=bench_root, tmp_root_base=local_tmp_base(),
        engine_factory=_engine_factory_with_vae_bs(engine_factory, eff_vae_bs), fleet_factory=fleet_factory,
    )
    sweep_results: list[dict[str, Any]] = []
    summary_by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for preset in policies:
        init_ov = _v2_time_window_policy_overrides(
            warmup_s=float(window_suite.warmup_s), steady_s=eff_steady_s, cooldown_s=float(window_suite.cooldown_s),
            think_range=(0.0, 0.0), think_dist="constant", think_median_s=0.0, think_sigma=0.0,
            slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
        )
        policy, _ = _policy_with_optional_bagel_quota(preset, num_gpus=num_gpus, base_ov=init_ov, gpu_memory_quota_mib=gpu_memory_quota_mib)
        specs = [
            SuiteRunSpec(
                suite=window_suite, target_qps=float(offered_qps),
                run_options=_window_run_opts(
                    window_suite, inter_turn_think_s_range=(max(0.0, float(t)), max(0.0, float(t))),
                    think_time_dist="constant", think_time_median_s=max(0.0, float(t)), think_time_sigma=0.0,
                    slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
                ),
                extra_fields={"think_time_s": max(0.0, float(t))},
            )
            for t in think_times_s
        ]

        def _on_think(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _p: str = preset) -> None:
            t_val = float(spec.extra_fields["think_time_s"])
            summary_by_policy[_p].append({
                "think_time_s": t_val, "kv_eviction_mode": str(getattr(rep, "kv_eviction_mode", "swap")),
                "kv_host_swap_outs": int(rep.kv_host_swap_outs), "kv_host_swap_ins": int(rep.kv_host_swap_ins),
                "kv_recompute_evictions": int(getattr(rep, "kv_recompute_evictions", 0)),
                "kv_recompute_events": int(getattr(rep, "kv_recompute_events", 0)),
                "kv_recompute_total_ms": float(getattr(rep, "kv_recompute_total_ms", 0.0)),
                "steady_oom_sessions": int(rep.steady_oom_sessions), "oom_sessions": int(rep.oom_sessions),
                "steady_state_survival_pct": float(rep.steady_state_survival_pct),
                "joint_slo_attainment_pct": float(rep.joint_slo_attainment_pct),
                "steady_turn_slo_attainment_pct": float(rep.steady_turn_slo_attainment_pct),
                "joint_slo_goodput_rps": float(rep.joint_slo_goodput_rps),
                "active_jct_p95_ms": float(rep.active_jct_p95_ms),
                "all_session_active_jct_p95_ms": rep.all_session_active_jct_p95_ms,
                "per_turn_stats": rep.per_turn_stats, "peak_nvml_used_mib": float(rep.peak_nvml_used_mib),
            })
            errs = compact.get("error_samples") or ()
            print(
                f"[M2.3-THINK] policy={_p} qps={offered_qps} think_s={t_val:.1f} n={len(window_suite.sessions)} "
                f"turn_slo={rep.steady_turn_slo_attainment_pct}% steady_slo={rep.joint_slo_attainment_pct}% "
                f"steady_surv={rep.steady_state_survival_pct}% active_jct_p95={rep.active_jct_p95_ms}ms "
                f"swaps={rep.kv_host_swap_outs} recomp_ev={getattr(rep, 'kv_recompute_events', 0)} "
                f"recomp_ms={getattr(rep, 'kv_recompute_total_ms', 0.0)} nvml_peak={rep.peak_nvml_used_mib}MiB "
                f"steady_oom={rep.steady_oom_sessions} err={rep.error_sessions}"
                + (f" sample_err={errs[0]!r}" if errs else ""),
                flush=True,
            )

        sweep_results.extend(runner.run_policy_sweep(
            policy, specs, tmp_tag=f"ms_m23think_{preset}", max_error_samples=5, include_cdf_outcomes=False, on_result=_on_think
        ))

    report = {
        "schema": "morphserve.osdi27.m23_think_time_sweep.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": num_gpus, "offered_qps": float(offered_qps), "vae_batch_size": int(eff_vae_bs),
        "arrival_duration_s": float(window_suite.arrival_duration_s), "warmup_s": float(window_suite.warmup_s),
        "steady_s": eff_steady_s, "cooldown_s": float(window_suite.cooldown_s),
        "num_sessions": len(window_suite.sessions), "think_times_s": [float(t) for t in think_times_s],
        "policies": list(policies), "summary_by_policy": dict(summary_by_policy), "think_time_sweep": sweep_results,
        "status": "ok" if all(r["error_sessions"] == 0 for r in sweep_results) else "check_failed",
    }
    print(f"wrote {write_json_report(output_dir / 'm23-think-time-report.json', report)}", flush=True)
    return report


def run_suite_b_skews_and_parity(
    model_dir: Path,
    bench_root: Path,
    output_dir: Path,
    num_gpus: int = 8,
    phase_shift_qps: float = 0.80,
    phase_shift_policies: tuple[str, ...] = DEFAULT_PHASE_SHIFT_POLICIES,
    include_static_skews: bool = False,
    skew_sessions: int = DEFAULT_SKEW_SESSIONS,
    skew_qps: float = 0.80,
    policies: tuple[str, ...] = MAIN_QPS_POLICIES,
    allow_eval_download: bool = False,
    arrival_duration_s: float = DEFAULT_ARRIVAL_DURATION_S,
    warmup_s: float = DEFAULT_WARMUP_S,
    steady_s: float = DEFAULT_STEADY_S,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    min_sessions: int = DEFAULT_MIN_SESSIONS,
    min_steady_sessions: int = 0,
    gpu_memory_quota_mib: float | None = None,
    skip_accuracy: bool = False,
    arrival_pattern: str = "dual_trace",
    arrival_cv: float | None = None,
    arrival_seed: int = 2026,
    slo_scale_k: float | None = None,
    dit_slo_scale_k: float | None = None,
    vae_batch_size: int = 1,
    *,
    engine_factory: Callable[..., Any] | None = None,
    fleet_factory: Callable[[EnginePolicyConfig], Any] | None = None,
) -> dict[str, Any]:
    """Suite B (1x8 GPUs): Part 1 Continuous 360s Online Phase-Shift + Part 2 Two-Tier Accuracy & Lossless Suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    eff_vae_bs = max(1, int(vae_batch_size))
    burst_deltas, gentd_deltas = _load_dual_traces(bench_root)
    tmp_base = local_tmp_base()
    runner = BenchmarkRunner(
        model_dir=model_dir, bench_root=bench_root, tmp_root_base=tmp_base,
        engine_factory=_engine_factory_with_vae_bs(engine_factory, eff_vae_bs), fleet_factory=fleet_factory,
    )

    # Part 1: Continuous 360s Online Modality Phase-Shift
    phase_suite = _load_or_build_phase_shift_suite(bench_root, burst_deltas, gentd_deltas, target_qps=phase_shift_qps, phase_duration_s=120.0)
    phase_ov = _v2_time_window_policy_overrides(
        warmup_s=float(phase_suite.warmup_s), steady_s=float(phase_suite.steady_s),
        cooldown_s=float(getattr(phase_suite, "cooldown_s", 0.0)),
        slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
    )
    phase_shift_results: list[dict[str, Any]] = []
    for preset in phase_shift_policies:
        policy, _ = _policy_with_optional_bagel_quota(preset, num_gpus=num_gpus, base_ov=phase_ov, gpu_memory_quota_mib=gpu_memory_quota_mib)

        def _on_phase(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _p: str = preset) -> None:
            compact["per_phase"] = compute_phase_breakdown(rep.sessions, suite_sessions=spec.suite.sessions)
            compact["time_series_10s"] = list(rep.time_series_10s)
            errs = compact.get("error_samples") or ()
            print(
                f"[M2.3-PHASE-SHIFT] policy={_p} n={len(spec.suite.sessions)} qps={spec.suite.base_qps} "
                f"eff_tput={rep.joint_slo_goodput_rps:.3f} steady_slo={rep.joint_slo_attainment_pct}% "
                f"steady_surv={rep.steady_state_survival_pct}% active_jct_p95={rep.active_jct_p95_ms}ms "
                f"ship={rep.path_a_ships} morph={rep.path_b_morphs} local_hot={rep.path_b_local_hot} "
                f"steady_oom={rep.steady_oom_sessions} err={rep.error_sessions}"
                + (f" sample_err={errs[0]!r}" if errs else ""),
                flush=True,
            )

        phase_shift_results.extend(runner.run_policy_sweep(
            policy, [SuiteRunSpec(suite=phase_suite, target_qps=None)],
            tmp_tag=f"ms_m23b_ps_{preset}", max_error_samples=5, include_cdf_outcomes=False, on_result=_on_phase,
        ))

    skew_results: list[dict[str, Any]] = []
    if include_static_skews:
        skew_suites = [
            (
                tag,
                build_time_window_suite(
                    WorkloadSuite.load_json(bench_root / rel), float(skew_qps),
                    burst_deltas if arrival_pattern == "dual_trace" else None,
                    gentd_deltas if arrival_pattern == "dual_trace" else None,
                    arrival_duration_s=arrival_duration_s, min_sessions=min_sessions, min_steady_sessions=min_steady_sessions,
                    max_sessions=skew_sessions if skew_sessions > 0 else None, warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
                    arrival_pattern=arrival_pattern, arrival_cv=arrival_cv, arrival_seed=arrival_seed,
                ),
            )
            for tag, rel in (("ar80_dit20", "suites/skew_ar80_dit20.json"), ("ar50_dit50", "suites/skew_ar50_dit50.json"), ("ar20_dit80", "suites/skew_ar20_dit80.json"))
        ]
        sk_ov = _v2_time_window_policy_overrides(
            warmup_s=warmup_s, steady_s=steady_s, cooldown_s=cooldown_s,
            slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k,
        )
        for preset in policies:
            policy, _ = _policy_with_optional_bagel_quota(preset, num_gpus=num_gpus, base_ov=sk_ov, gpu_memory_quota_mib=gpu_memory_quota_mib)
            sk_specs = [
                SuiteRunSpec(
                    suite=sk_s,
                    target_qps=float(skew_qps),
                    run_options=_window_run_opts(sk_s, slo_scale_k=slo_scale_k, dit_slo_scale_k=dit_slo_scale_k),
                    extra_fields={"skew_tag": tag},
                )
                for tag, sk_s in skew_suites
            ]

            def _on_skew(spec: SuiteRunSpec, rep: Any, compact: dict[str, Any], _p: str = preset) -> None:
                errs = compact.get("error_samples") or ()
                print(
                    f"[M2.3-SKEW] policy={_p} skew={spec.extra_fields['skew_tag']} n={len(spec.suite.sessions)} "
                    f"steady_goodput={rep.joint_slo_goodput_rps:.3f} steady_slo={rep.joint_slo_attainment_pct}% "
                    f"ship={rep.path_a_ships} morph={rep.path_b_morphs} local_hot={rep.path_b_local_hot} "
                    f"oom={rep.oom_sessions} err={rep.error_sessions}" + (f" sample_err={errs[0]!r}" if errs else ""),
                    flush=True,
                )

            skew_results.extend(runner.run_policy_sweep(
                policy, sk_specs, tmp_tag=f"ms_m23b_sk_{preset}", max_error_samples=5,
                include_cdf_outcomes=False, attach_init_shmem=False, on_result=_on_skew,
            ))

    # Part 2: Two-Tier Accuracy & Lossless Suite (optional via --skip-accuracy for phase-shift-only runs)
    strict_summary: dict[str, Any] | None = None
    two_tier_payload: dict[str, Any] | None = None
    strict_gate_ok = True
    if not skip_accuracy:
        acc_suite = build_m3_active_accuracy_suite(bench_root, num_co_creation=36, num_edit_4turn=45, num_multiturn_mmvet=48, num_cot_geneval=36)
        tmp_acc_root = tmp_base / "ms_m23_parity_outputs"
        shutil.rmtree(tmp_acc_root, ignore_errors=True)
        parity_runs: dict[str, dict[str, dict[str, Any]]] = {}
        tier_latencies: dict[str, dict[str, Any]] = {}
        tier_specs = (
            ("monolithic_dp", "monolithic_dp", {"allow_cascade_cfg_split": False, "max_ar_batch_size": 1}, 0.20),
            ("strict_lossless", "morphserve", {"allow_cascade_cfg_split": False, "max_ar_batch_size": 1}, 0.20),
            ("batched_ar_concurrent", "morphserve", {"allow_cascade_cfg_split": False, "max_ar_batch_size": 8}, 0.80),
            ("cascade_cfg_fast", "morphserve", {"allow_cascade_cfg_split": True, "max_ar_batch_size": 1}, 0.20),
        )
        acc_run_opts = RunWindowOptions(
            inter_turn_think_s_range=(0.0, 0.0), think_time_dist="constant", think_time_median_s=0.0,
            think_time_sigma=0.0, steady_window_mode="session_trim", steady_state_trim_frac=0.0,
        )
        try:
            for tier_label, preset_name, extra_ov, tier_qps in tier_specs:
                pol = EnginePolicyConfig.from_preset(
                    preset_name, num_gpus=num_gpus, inter_turn_think_s_range=(0.0, 0.0), think_time_dist="constant",
                    think_time_median_s=0.0, think_time_sigma=0.0, steady_window_mode="session_trim", steady_state_trim_frac=0.0, **extra_ov,
                )
                with runner.session(pol, tmp_tag=f"ms_m23_acc_{tier_label}") as sess:
                    rep = sess.run_suite(acc_suite, target_qps=float(tier_qps), save_outputs_dir=tmp_acc_root / tier_label, run_options=acc_run_opts)
                    parity_runs[tier_label] = {s["session_id"]: s for s in rep.sessions}
                    b_widths = [int(w) for s in rep.sessions for w in (s.get("ar_batch_widths") or ())]
                    tier_latencies[tier_label] = {
                        "policy_preset": preset_name, "allow_cascade_cfg_split": bool(extra_ov["allow_cascade_cfg_split"]),
                        "max_ar_batch_size": int(extra_ov["max_ar_batch_size"]), "target_qps": float(tier_qps),
                        "ar_turns_total": len(b_widths), "batched_ar_turns_b_ge_2": sum(w >= 2 for w in b_widths),
                        "max_observed_ar_batch_width": max(b_widths) if b_widths else 1,
                        "wall_seconds": round(float(rep.wall_seconds), 2), "completed_sessions": int(rep.completed_sessions),
                        "oom_sessions": int(rep.oom_sessions), "error_sessions": int(rep.error_sessions),
                        "ar_ttft_p50_ms": float(rep.ar_ttft_p50_ms), "ar_tpot_p50_ms": float(rep.ar_tpot_p50_ms),
                        "ar_tpot_p95_ms": float(rep.ar_tpot_p95_ms), "dit_turn_p50_ms": float(rep.dit_turn_p50_ms),
                        "dit_turn_p95_ms": float(rep.dit_turn_p95_ms), "active_jct_p50_ms": float(rep.active_jct_p50_ms),
                        "active_jct_p95_ms": float(rep.active_jct_p95_ms),
                    }
                    acc_err = [str(s.get("error", ""))[:240] for s in rep.sessions if s.get("status") == "error"][:5]
                    print(
                        f"[M2.3-ACCURACY] tier={tier_label} preset={preset_name} qps={tier_qps} "
                        f"max_ar_b={extra_ov['max_ar_batch_size']} b>=2={tier_latencies[tier_label]['batched_ar_turns_b_ge_2']} "
                        f"cascade_cfg={extra_ov['allow_cascade_cfg_split']} n={len(acc_suite.sessions)} ok={rep.completed_sessions} "
                        f"dit_p50={rep.dit_turn_p50_ms}ms dit_p95={rep.dit_turn_p95_ms}ms oom={rep.oom_sessions} err={rep.error_sessions}"
                        + (f" sample_err={acc_err[0]!r}" if acc_err else ""),
                        flush=True,
                    )

            evaluator = ExactnessEvaluator(bench_root=bench_root, allow_hf_download=allow_eval_download)

            def _summarize_tier(cand_key: str, *, strict_ssim_1: bool) -> dict[str, Any]:
                ev = evaluator.evaluate_parity_and_quality(
                    acc_suite.sessions, list(parity_runs["monolithic_dp"].values()), list(parity_runs[cand_key].values()),
                    bench_root=bench_root, strict_ssim_1=strict_ssim_1,
                )
                ref_errs = [f"{sid}: {str(s.get('error', ''))[:200]}" for sid, s in parity_runs["monolithic_dp"].items() if s.get("status") == "error"]
                cand_errs = [f"{sid}: {str(s.get('error', ''))[:200]}" for sid, s in parity_runs[cand_key].items() if s.get("status") == "error"]
                return {
                    **ev, "tier_name": cand_key, "gating": bool(strict_ssim_1),
                    "accuracy_suite_name": acc_suite.name, "accuracy_total_sessions": len(acc_suite.sessions),
                    "ref_error_sessions": len(ref_errs), "morphserve_error_sessions": len(cand_errs),
                    "ref_error_samples": ref_errs[:5], "morphserve_error_samples": cand_errs[:5],
                    "interleaved_co_creation_sessions": sum(s.quadrant == "interleaved_co_creation" for s in acc_suite.sessions),
                    "multiturn_4turn_edit_sessions": sum(s.quadrant == "multiturn_edit" and len(s.turns) == 4 for s in acc_suite.sessions),
                    "multiturn_mmvet_sessions": sum(s.quadrant == "multi_image_vqa" for s in acc_suite.sessions),
                    "visual_cot_highres_sessions": sum(s.quadrant in ("visual_cot_highres", "visual_cot") for s in acc_suite.sessions),
                    "latency": tier_latencies[cand_key],
                }

            strict_summary = _summarize_tier("strict_lossless", strict_ssim_1=True)
            batched_ar_summary = _summarize_tier("batched_ar_concurrent", strict_ssim_1=False)
            fast_summary = _summarize_tier("cascade_cfg_fast", strict_ssim_1=False)
            ref_p50 = max(1e-6, float(tier_latencies["monolithic_dp"]["dit_turn_p50_ms"]))
            strict_p50 = max(1e-6, float(tier_latencies["strict_lossless"]["dit_turn_p50_ms"]))
            fast_p50 = max(1e-6, float(tier_latencies["cascade_cfg_fast"]["dit_turn_p50_ms"]))
            pareto = {
                "strict_lossless_dit_p50_ms": tier_latencies["strict_lossless"]["dit_turn_p50_ms"],
                "batched_ar_concurrent_dit_p50_ms": tier_latencies["batched_ar_concurrent"]["dit_turn_p50_ms"],
                "cascade_cfg_fast_dit_p50_ms": tier_latencies["cascade_cfg_fast"]["dit_turn_p50_ms"],
                "monolithic_dp_dit_p50_ms": tier_latencies["monolithic_dp"]["dit_turn_p50_ms"],
                "cascade_cfg_speedup_vs_strict_x": round(strict_p50 / fast_p50, 3),
                "cascade_cfg_speedup_vs_monolithic_x": round(ref_p50 / fast_p50, 3),
                "strict_lossless_pass": bool(strict_summary["lossless_pass"]),
                "batched_ar_concurrent_turns_b_ge_2": tier_latencies["batched_ar_concurrent"]["batched_ar_turns_b_ge_2"],
                "batched_ar_concurrent_max_batch_width": tier_latencies["batched_ar_concurrent"]["max_observed_ar_batch_width"],
                "batched_ar_concurrent_mmvet_delta_pct": batched_ar_summary.get("mmvet_delta_pct"),
                "batched_ar_concurrent_geneval_delta_pct": batched_ar_summary.get("geneval_delta_pct"),
                "batched_ar_concurrent_clip_t_delta_pct": batched_ar_summary.get("clip_t_delta_pct"),
                "batched_ar_concurrent_mean_ssim": batched_ar_summary["image_mean_ssim"],
                "cascade_cfg_fast_mean_ssim": fast_summary["image_mean_ssim"],
                "cascade_cfg_fast_chained_mean_ssim": fast_summary["chained_multiturn_mean_ssim"],
                "cascade_cfg_fast_post_dit_ar_exact_pct": fast_summary["post_dit_ar_exact_match_pct"],
                "cascade_cfg_fast_geneval_delta_pct": fast_summary["geneval_delta_pct"],
                "cascade_cfg_fast_clip_t_delta_pct": fast_summary["clip_t_delta_pct"],
            }
            two_tier_payload = {
                "suite_name": acc_suite.name, "total_sessions": len(acc_suite.sessions),
                "reference_latency": tier_latencies["monolithic_dp"],
                "strict_lossless": strict_summary, "batched_ar_concurrent": batched_ar_summary,
                "cascade_cfg_fast": fast_summary, "pareto_comparison": pareto,
            }
            strict_gate_ok = bool(strict_summary["lossless_pass"] and strict_summary["ref_error_sessions"] == 0 and strict_summary["morphserve_error_sessions"] == 0)
        finally:
            shutil.rmtree(tmp_acc_root, ignore_errors=True)

    report = {
        "schema": "morphserve.osdi27.m23_suite_b.v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_gpus": num_gpus,
        "vae_batch_size": int(eff_vae_bs),
        "phase_shift_360s": {
            "suite_name": phase_suite.name, "offered_qps": float(phase_suite.base_qps),
            "arrival_duration_s": float(phase_suite.arrival_duration_s), "warmup_s": float(phase_suite.warmup_s),
            "steady_s": float(phase_suite.steady_s), "num_sessions": len(phase_suite.sessions),
            "phase_schedule": list(phase_suite.phase_schedule), "policies": list(phase_shift_policies),
            "results": phase_shift_results,
        },
        "include_static_skews": bool(include_static_skews), "skew_qps": float(skew_qps),
        "skew_sessions_per_point": int(skew_sessions), "skew_sweep": skew_results,
        "skip_accuracy": bool(skip_accuracy),
        "lossless_parity": strict_summary,
        "two_tier_accuracy": two_tier_payload,
        "status": "ok" if (all(r["error_sessions"] == 0 for r in phase_shift_results + skew_results) and strict_gate_ok) else "check_failed",
    }
    print(f"wrote {write_json_report(output_dir / 'm23-suite-b-report.json', report)}", flush=True)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the Phase-2 M2.3 BAGEL-7B-MoT Interleaved-Bench v2 runner."""
    parser = argparse.ArgumentParser(description="MorphServe Phase-2 M2.3 BAGEL-7B-MoT Interleaved-Bench v2 Runner")
    parser.add_argument("--mode", choices=("suite_a", "suite_a_lowqps", "think_time_sweep", "suite_b"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--bench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--arrival-duration-s", type=float, default=DEFAULT_ARRIVAL_DURATION_S)
    parser.add_argument("--warmup-s", type=float, default=DEFAULT_WARMUP_S)
    parser.add_argument("--steady-s", type=float, default=DEFAULT_STEADY_S)
    parser.add_argument("--cooldown-s", type=float, default=DEFAULT_COOLDOWN_S)
    parser.add_argument("--min-sessions", type=int, default=DEFAULT_MIN_SESSIONS)
    parser.add_argument("--min-steady-sessions", type=int, default=0)
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--qps-points", type=str, default=None)
    parser.add_argument("--ablation-qps", type=float, default=1.10)
    parser.add_argument(
        "--policies",
        type=str,
        default=None,
        help=(
            "Comma-separated policy presets (e.g., morphserve,monolithic_dp,static_nccl_fission,"
            "static_nccl_fission_kvswap,prism_tetriserve_coloc,graceful_admission_coloc,morphserve_kv_recompute). "
            f"Selectable: {','.join(SELECTABLE_POLICIES)}"
        ),
    )
    parser.add_argument("--gpu-memory-quota-mib", type=float, default=None)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--ablations-only", action="store_true")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--think-qps", type=float, default=None)
    parser.add_argument("--think-times", type=str, default="0.0,5.0,15.0,30.0")
    parser.add_argument("--phase-shift-qps", type=float, default=None)
    parser.add_argument("--include-static-skews", action="store_true")
    parser.add_argument("--skew-qps", type=float, default=0.80)
    parser.add_argument("--skew-sessions", type=int, default=None)
    parser.add_argument("--merge-suite-a-report", type=Path, default=None)
    parser.add_argument("--allow-eval-download", action="store_true")
    parser.add_argument(
        "--arrival-pattern",
        choices=("dual_trace", "gamma"),
        default="dual_trace",
        help="Arrival schedule generator: 'dual_trace' (BurstGPT+GenTD26 default) or 'gamma' (synthetic Gamma(CV)).",
    )
    parser.add_argument("--arrival-cv", type=float, default=None, help="Target inter-arrival CV for --arrival-pattern gamma.")
    parser.add_argument("--arrival-seed", type=int, default=2026, help="PRNG seed for --arrival-pattern gamma.")
    parser.add_argument("--slo-scale-k", type=float, default=None, help="AR SLO scale multiplier k_ar (TTFT/TPOT).")
    parser.add_argument("--dit-slo-scale-k", type=float, default=None, help="DiT SLO scale multiplier k_dit (512/1024).")
    parser.add_argument(
        "--vae-batch-size",
        type=int,
        default=1,
        help="Candidate latent batch size for FLUX VAE decode per DiT turn (default: 1; e.g., 2 for native 40 GB b=2 multi-candidate decode).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.arrival_cv is not None and float(args.arrival_cv) < 0.0:
        raise ValueError(f"--arrival-cv must be >= 0.0, got {args.arrival_cv}")
    if int(args.vae_batch_size) < 1:
        raise ValueError(f"--vae-batch-size must be >= 1, got {args.vae_batch_size}")
    parsed_qps = tuple(parse_csv_floats(args.qps_points))
    parsed_policies = tuple(parse_csv_strings(args.policies))
    invalid = [p for p in parsed_policies if not is_valid_policy_name(p)]
    if invalid:
        raise ValueError(f"Unsupported policy preset(s) in --policies: {invalid}; valid={SELECTABLE_POLICIES}")
    common = dict(
        model_dir=args.model_dir, bench_root=args.bench_root, output_dir=args.output_dir, num_gpus=args.num_gpus,
        arrival_duration_s=args.arrival_duration_s, warmup_s=args.warmup_s, steady_s=args.steady_s,
        cooldown_s=args.cooldown_s, min_sessions=args.min_sessions, min_steady_sessions=args.min_steady_sessions,
        gpu_memory_quota_mib=args.gpu_memory_quota_mib,
        arrival_pattern=args.arrival_pattern, arrival_cv=args.arrival_cv, arrival_seed=args.arrival_seed,
        slo_scale_k=args.slo_scale_k, dit_slo_scale_k=args.dit_slo_scale_k,
        vae_batch_size=int(args.vae_batch_size),
    )
    if args.mode == "suite_a":
        rep = run_suite_a_qps_and_ablations(
            **common, max_sessions=args.max_sessions, qps_points=parsed_qps or DEFAULT_SUITE_A_QPS,
            ablation_qps=args.ablation_qps, policies=parsed_policies or MAIN_QPS_POLICIES,
            skip_ablations=args.skip_ablations, ablations_only=args.ablations_only,
        )
    elif args.mode == "suite_a_lowqps":
        rep = run_suite_a_lowqps_and_cdf(
            **common, max_sessions=args.max_sessions, qps_points=parsed_qps or DEFAULT_LOWQPS_POINTS,
            policies=parsed_policies or MAIN_QPS_POLICIES, merge_suite_a_report=args.merge_suite_a_report,
        )
    elif args.mode == "think_time_sweep":
        eff_qps = float(args.think_qps) if args.think_qps is not None else (float(parsed_qps[0]) if parsed_qps else 0.60)
        rep = run_think_time_sweep(
            **common, max_sessions=args.max_sessions, offered_qps=eff_qps,
            think_times_s=tuple(parse_csv_floats(args.think_times)) or DEFAULT_THINK_TIMES_S,
            policies=parsed_policies or DEFAULT_THINK_TIME_POLICIES,
        )
    else:
        eff_skew = int(args.skew_sessions) if args.skew_sessions is not None else (int(args.max_sessions) if args.max_sessions is not None else DEFAULT_SKEW_SESSIONS)
        eff_ps_qps = float(args.phase_shift_qps) if args.phase_shift_qps is not None else (float(parsed_qps[0]) if parsed_qps else 0.80)
        rep = run_suite_b_skews_and_parity(
            **common, phase_shift_qps=eff_ps_qps, phase_shift_policies=parsed_policies or DEFAULT_PHASE_SHIFT_POLICIES,
            include_static_skews=args.include_static_skews, skew_sessions=eff_skew, skew_qps=args.skew_qps,
            policies=parsed_policies or MAIN_QPS_POLICIES, allow_eval_download=args.allow_eval_download,
            skip_accuracy=args.skip_accuracy,
        )
    return 0 if rep.get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
