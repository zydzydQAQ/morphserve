"""Phase-1 Module 4 live A100 validation: `[B, D]` Packed AR + Adaptive `k>=1` Layer-Chunk Preemption + M1+M3+M4 Stack."""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import time
from typing import Any

from morphserve.bench.exactness import (
    LocalLLMJudge,
    MMVET_SCORER_LEXICAL_PROXY,
    MMVET_SCORER_LLM_JUDGE_LOCAL,
    compute_ssim_rgb,
    is_degenerate_mmvet_output,
    percentile as _pct,
    pil_sha256 as _pil_sha256,
    resolve_local_llm_judge_dir,
    score_mmvet_answer,
    score_mmvet_lexical_proxy,
)
from morphserve.bench.harness import (
    bagel_prepare_text_ctx,
    bagel_run_dit_generate,
    bagel_update_image_ctx_cpu_pil,
    bagel_update_text_ctx,
    destroy_dist_if_initialized,
    write_json_report,
)
from morphserve.kernels import GpuInPlaceLoopback, SharedPrefixCache, cow_fork_context, rebind_cow_prefix
from morphserve.models import build_bagel_expert_partition, load_bagel_pipeline
from morphserve.vmm import LayerExpertPager, TriPoolVMM, VmmNaiveCache
from morphserve.worker import ArDecodeTask, BagelExecutionInterceptor, UnifiedPreemptiveScheduler


def _trial_ar_exact_or_staggered_parity(r: dict) -> bool:
    """Honest per-trial parity gate: require exact B=1/B=2 token match, or exact pre-overlap prefix on staggered B=2."""
    if r.get("ar1_bit_exact") and r.get("ar2_bit_exact"):
        return True
    if r.get("staggered_b2"):
        return bool(r.get("ar1_pre_b2_exact") and int(r.get("ar_steps_executed", 0)) >= 40)
    return False


def _aggregate_mixed_trials(trials: list[dict], *, num_trials: int) -> dict:
    """Aggregate multi-trial mixed AR+DiT telemetry without cross-trial boolean mismatches."""
    import numpy as np

    def _med(vals: list[float]) -> float:
        return round(float(np.median(vals)), 2)

    def _iqr(vals: list[float]) -> float:
        return round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 2)

    oh_vals = [float(r["switching_overhead_pct"]) for r in trials]
    tpot50_vals = [float(r["ar_tpot_p50_ms"]) for r in trials]
    tpot99_vals = [float(r["ar_tpot_p99_ms"]) for r in trials]
    order = sorted(range(len(trials)), key=lambda i: oh_vals[i])
    rep = dict(trials[order[len(order) // 2]])
    rep.update({
        "num_trials": int(num_trials),
        "ar_ttft_max_ms": _med([float(r["ar_ttft_max_ms"]) for r in trials]),
        "ar_tpot_p50_ms": _med(tpot50_vals),
        "ar_tpot_p50_iqr_ms": _iqr(tpot50_vals),
        "ar_tpot_p95_ms": _med([float(r["ar_tpot_p95_ms"]) for r in trials]),
        "ar_tpot_p99_ms": _med(tpot99_vals),
        "ar_tpot_p99_iqr_ms": _iqr(tpot99_vals),
        "tpot_slo_attainment_pct": round(float(np.median([float(r["tpot_slo_attainment_pct"]) for r in trials])), 1),
        "dit_wall_ms": _med([float(r["dit_wall_ms"]) for r in trials]),
        "total_wall_ms": _med([float(r["total_wall_ms"]) for r in trials]),
        "ar_compute_ms": _med([float(r["ar_compute_ms"]) for r in trials]),
        "solo_ar_equiv_ms": _med([float(r.get("solo_ar_equiv_ms", r["ar_compute_ms"])) for r in trials]),
        "dit_stream_delta_ms": _med([float(r.get("dit_stream_delta_ms", r["switching_overhead_ms"])) for r in trials]),
        "ar_interleave_inflation_ms": _med([float(r.get("ar_interleave_inflation_ms", 0.0)) for r in trials]),
        "switching_overhead_ms": _med([float(r["switching_overhead_ms"]) for r in trials]),
        "switching_overhead_pct": _med(oh_vals),
        "switching_overhead_pct_iqr": _iqr(oh_vals),
        "switching_overhead_trials_pct": [round(x, 2) for x in oh_vals],
        "max_microbatch_size": max(int(r.get("max_microbatch_size", 1)) for r in trials),
        "dit_bit_exact": all(bool(r["dit_bit_exact"]) for r in trials),
        "ar1_bit_exact": all(bool(r["ar1_bit_exact"]) for r in trials),
        "ar2_bit_exact": all(bool(r["ar2_bit_exact"]) for r in trials),
        "ar1_greedy_token_match_pct": round(min(float(r["ar1_greedy_token_match_pct"]) for r in trials), 2),
        "ar2_greedy_token_match_pct": round(min(float(r["ar2_greedy_token_match_pct"]) for r in trials), 2),
        "greedy_token_match_pct": round(min(float(r["greedy_token_match_pct"]) for r in trials), 2),
        "staggered_b2": any(bool(r.get("staggered_b2", False)) for r in trials),
        "ar1_pre_b2_exact": all(bool(r.get("ar1_pre_b2_exact", False)) for r in trials),
        "ar2_b2_prefix_exact": all(bool(r.get("ar2_b2_prefix_exact", False)) for r in trials),
        "ar_parity_all_trials_ok": all(_trial_ar_exact_or_staggered_parity(r) for r in trials),
    })
    return rep


def _make_ar_task(
    pipeline: Any, base_ctx: dict[str, Any], req_id: str, max_tokens: int, tpot_slo_ms: float, *, vmm: TriPoolVMM | None = None
) -> ArDecodeTask:
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    if vmm is not None:
        num_layers = pipeline.bagel.config.llm_config.num_hidden_layers
        kv_cache = VmmNaiveCache.create_for_bagel(NaiveCache, num_layers, vmm)
        src_pkv = base_ctx["past_key_values"]
        for lidx in range(num_layers):
            if src_pkv.key_cache[lidx] is not None:
                kv_cache.key_cache[lidx] = src_pkv.key_cache[lidx]
                kv_cache.value_cache[lidx] = src_pkv.value_cache[lidx]
    else:
        kv_cache = deepcopy(base_ctx["past_key_values"])

    start_inp = pipeline.bagel.prepare_start_tokens(base_ctx["kv_lens"], base_ctx["ropes"], pipeline.new_token_ids)
    return ArDecodeTask(
        req_id=req_id,
        kv_cache=kv_cache,
        curr_tokens=start_inp["packed_start_tokens"].to(pipeline.device),
        pos_ids=start_inp["packed_query_position_ids"].to(pipeline.device),
        max_tokens=max_tokens,
        end_token_id=pipeline.new_token_ids["eos_token_id"],
        tpot_slo_ms=tpot_slo_ms,
        _curr_tok_int=int(start_inp["packed_start_tokens"].reshape(-1)[0].item()),
    )


def _prepare_vqa_ctx(pipeline: Any, image_path: Path, question: str) -> dict[str, Any]:
    from PIL import Image
    from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

    ctx: dict[str, Any] = {
        "kv_lens": [0], "ropes": [0],
        "past_key_values": NaiveCache(pipeline.bagel.config.llm_config.num_hidden_layers),
    }
    with Image.open(image_path) as raw:
        pil_img = raw.convert("RGB")
        pil_img.load()
    bagel_update_image_ctx_cpu_pil(pipeline, ctx, pil_img, update_vae=False, update_vit=True)
    bagel_update_text_ctx(pipeline, ctx, question)
    return ctx


def _run_dit_nosync(pipeline: Any, main_ctx: Any, cfg_text_ctx: Any, cfg_img_ctx: Any, prompt: str, steps: int = 20, seed: int = 52) -> Any:
    img, _, _ = bagel_run_dit_generate(
        pipeline, main_ctx, cfg_text_ctx, cfg_img_ctx, prompt,
        steps=steps, seed=seed, height=512, width=512, sync_before=False, sync_after=False,
    )
    return img


def _drain_ar_tasks(pipeline: Any, tasks: list[ArDecodeTask]) -> float:
    import torch

    sched = UnifiedPreemptiveScheduler(pipeline, mode="non_preemptive")
    for tk in tasks:
        sched.schedule_ar_arrival(0.0, tk)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with sched.run_session(), torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        sched.drain_remaining_ar_tasks()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def _resolve_mmvet_question_limit(mmvet_max_questions: int = 0, mmvet_items_count: int | None = None) -> int:
    """Resolve effective MM-Vet question limit (`0` = ALL available questions, e.g. 218/218)."""
    if int(mmvet_max_questions) > 0:
        return int(mmvet_max_questions)
    if mmvet_items_count is not None and int(mmvet_items_count) > 0:
        return int(mmvet_items_count)
    return 0


def _select_mmvet_subset(mmvet_valid: list[dict[str, Any]], max_questions: int) -> list[dict[str, Any]]:
    """Select all available questions (`max_questions <= 0`) or a strictly distinct evenly-strided subset."""
    if not mmvet_valid:
        return []
    if max_questions <= 0 or max_questions >= len(mmvet_valid):
        return list(mmvet_valid)
    n_total = len(mmvet_valid)
    return [mmvet_valid[int(i * n_total / max_questions)] for i in range(max_questions)]


def _token_match_pct(seq_a: list[int], seq_b: list[int]) -> float:
    denom = max(1, max(len(seq_a), len(seq_b)))
    return 100.0 * sum(a == b for a, b in zip(seq_a, seq_b)) / float(denom)


def _measure_batch_invariant_self_consistency(
    pipeline: Any,
    interceptor: BagelExecutionInterceptor,
    ctxs: list[dict[str, Any]],
    *,
    slo_ms: float,
    batch_sizes: tuple[int, ...] = (1, 2, 3, 4),
    max_decode_tokens: int = 24,
) -> dict[str, Any]:
    """Measure `B=1..4` logit & greedy decode self-consistency for `batch_invariant_decode=True` vs stock cuBLAS."""
    import torch

    if not ctxs:
        return {"available": False, "batch_sizes_tested": []}
    eff_bs = [b for b in batch_sizes if 1 <= b <= len(ctxs)]
    if not eff_bs:
        eff_bs = [1]
    max_b = max(eff_bs)
    prev_bi = interceptor.batch_invariant_decode

    def _step0_logits(sub_ctxs: list[dict[str, Any]], *, use_bi: bool) -> Any:
        interceptor.set_batch_invariant_decode(use_bi)
        tks = [_make_ar_task(pipeline, c, f"bi_probe_{i}", 2, slo_ms) for i, c in enumerate(sub_ctxs)]
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = interceptor.forward_ar_step_batch(
                [t.curr_tokens for t in tks],
                [t.pos_ids for t in tks],
                [t.kv_cache for t in tks],
                update_past_key_values=False,
                return_logits=True,
            )
        torch.cuda.synchronize()
        return logits.detach().clone()

    per_b: dict[str, Any] = {}
    all_logit_exact = True
    all_decode_exact = True
    cublas_drifts_detected = 0
    max_diff_vs_cublas_overall = 0.0
    b1_diff_vs_cublas = 0.0
    b4_diff_vs_cublas = 0.0

    try:
        # Step-0 logits at B=1 for each context under both batch_invariant and stock cuBLAS.
        bi_b1_rows = [_step0_logits([ctxs[i]], use_bi=True) for i in range(max_b)]
        cublas_b1_rows = [_step0_logits([ctxs[i]], use_bi=False) for i in range(max_b)]

        # Multi-step greedy decode references at B=1 under batch_invariant_decode=True.
        interceptor.set_batch_invariant_decode(True)
        bi_b1_decode_toks: list[list[int]] = []
        for i in range(max_b):
            tk = _make_ar_task(pipeline, ctxs[i], f"bi_dec_b1_{i}", max_decode_tokens, slo_ms)
            _drain_ar_tasks(pipeline, [tk])
            bi_b1_decode_toks.append(list(tk.generated_token_ids))

        for b in eff_bs:
            bi_b_logits = _step0_logits(ctxs[:b], use_bi=True)
            cublas_b_logits = _step0_logits(ctxs[:b], use_bi=False)
            bi_ref = torch.cat(bi_b1_rows[:b], dim=0)
            cublas_ref = torch.cat(cublas_b1_rows[:b], dim=0)

            bi_max_diff = float((bi_b_logits.float() - bi_ref.float()).abs().max().item())
            bi_exact = bool(torch.equal(bi_b_logits, bi_ref))
            bi_argmax_match = 100.0 * float((bi_b_logits.argmax(dim=-1) == bi_ref.argmax(dim=-1)).float().mean().item())

            cb_max_diff = float((cublas_b_logits.float() - cublas_ref.float()).abs().max().item())
            cb_exact = bool(torch.equal(cublas_b_logits, cublas_ref))
            cb_argmax_match = 100.0 * float((cublas_b_logits.argmax(dim=-1) == cublas_ref.argmax(dim=-1)).float().mean().item())

            vs_cb_abs = (bi_b_logits.float() - cublas_b_logits.float()).abs()
            vs_cb_max = float(vs_cb_abs.max().item())
            vs_cb_mean = float(vs_cb_abs.mean().item())
            vs_cb_argmax_match = 100.0 * float((bi_b_logits.argmax(dim=-1) == cublas_b_logits.argmax(dim=-1)).float().mean().item())

            if not bi_exact:
                all_logit_exact = False
            if b > 1 and not cb_exact:
                cublas_drifts_detected += 1
            max_diff_vs_cublas_overall = max(max_diff_vs_cublas_overall, vs_cb_max)
            if b == 1:
                b1_diff_vs_cublas = vs_cb_max
            if b == 4:
                b4_diff_vs_cublas = vs_cb_max

            # Multi-step greedy decode at batch width B with batch_invariant_decode=True.
            interceptor.reset_ar_telemetry()
            interceptor.set_batch_invariant_decode(True)
            b_tasks = [_make_ar_task(pipeline, ctxs[i], f"bi_dec_b{b}_{i}", max_decode_tokens, slo_ms) for i in range(b)]
            wall_ms = _drain_ar_tasks(pipeline, b_tasks)
            seq_exact_cnt = sum(1 for i, t in enumerate(b_tasks) if list(t.generated_token_ids) == bi_b1_decode_toks[i])
            tok_match_avg = sum(_token_match_pct(list(t.generated_token_ids), bi_b1_decode_toks[i]) for i, t in enumerate(b_tasks)) / float(b)
            if seq_exact_cnt != b:
                all_decode_exact = False
            step_p50_ms = _pct(b_tasks[0].inter_token_latencies_ms(), 50)

            per_b[f"B={b}"] = {
                "bi_b1_logit_bit_exact": bi_exact,
                "bi_b1_logit_max_abs_diff": round(bi_max_diff, 6),
                "bi_b1_argmax_match_pct": round(bi_argmax_match, 2),
                "cublas_b1_logit_bit_exact": cb_exact,
                "cublas_b1_logit_max_abs_diff": round(cb_max_diff, 6),
                "cublas_b1_argmax_match_pct": round(cb_argmax_match, 2),
                "bi_vs_cublas_logit_max_abs_diff": round(vs_cb_max, 6),
                "bi_vs_cublas_logit_mean_abs_diff": round(vs_cb_mean, 6),
                "bi_vs_cublas_argmax_match_pct": round(vs_cb_argmax_match, 2),
                "bi_decode_b1_exact_seq_match_pct": round(100.0 * seq_exact_cnt / float(b), 2),
                "bi_decode_b1_mean_token_match_pct": round(tok_match_avg, 2),
                "bi_step_p50_ms": step_p50_ms,
                "bi_wall_ms": round(wall_ms, 2),
                "batch_invariant_gemm_calls": int(interceptor.batch_invariant_gemm_calls),
            }
            del b_tasks, bi_b_logits, cublas_b_logits
    finally:
        interceptor.set_batch_invariant_decode(prev_bi)
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "available": True,
        "batch_sizes_tested": eff_bs,
        "max_decode_tokens": int(max_decode_tokens),
        "all_b1_to_b4_logit_bit_exact": bool(all_logit_exact),
        "all_b1_to_b4_decode_bit_exact": bool(all_decode_exact),
        "all_b1_to_b4_bit_exact": bool(all_logit_exact and all_decode_exact),
        "cublas_batch_drifts_detected": int(cublas_drifts_detected),
        "max_logit_diff_vs_cublas": round(max_diff_vs_cublas_overall, 6),
        "b1_logit_max_abs_diff_vs_cublas": round(b1_diff_vs_cublas, 6),
        "b4_logit_max_abs_diff_vs_cublas": round(b4_diff_vs_cublas, 6),
        "per_b": per_b,
    }


def _build_mmvet_report_payload(
    mmvet_subset: list[dict[str, Any]],
    *,
    total_available_items: int,
    max_ar_tokens: int,
    mmvet_scorer: str,
    b1_texts: list[str],
    b1_tok_ids: list[list[int]],
    b4_texts: list[str],
    b4_tok_ids: list[list[int]],
    judge: LocalLLMJudge | None = None,
    bi_b1_texts: list[str] | None = None,
    bi_b1_tok_ids: list[list[int]] | None = None,
    bi_b4_texts: list[str] | None = None,
    bi_b4_tok_ids: list[list[int]] | None = None,
    bi_gemm_calls_b1: int = 0,
    bi_gemm_calls_b4: int = 0,
    bi_self_consistency: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble transparent two-tier (`lexical_f1_proxy` + `llm_judge_local`) MM-Vet & BI accuracy report."""
    n_items = len(mmvet_subset)
    b1_lex_scores = [float(score_mmvet_lexical_proxy(b1_texts[i], str(mmvet_subset[i]["answer"]))) for i in range(n_items)]
    b4_lex_scores = [float(score_mmvet_lexical_proxy(b4_texts[i], str(mmvet_subset[i]["answer"]))) for i in range(n_items)]
    b1_degen = [bool(is_degenerate_mmvet_output(t)) for t in b1_texts]
    b4_degen = [bool(is_degenerate_mmvet_output(t)) for t in b4_texts]

    b1_lex_pct = round(100.0 * sum(b1_lex_scores) / max(1, n_items), 2)
    b4_lex_pct = round(100.0 * sum(b4_lex_scores) / max(1, n_items), 2)
    delta_lex_pct = round(b4_lex_pct - b1_lex_pct, 2)

    has_bi = (
        bi_b1_texts is not None
        and bi_b1_tok_ids is not None
        and bi_b4_texts is not None
        and bi_b4_tok_ids is not None
        and len(bi_b1_texts) == n_items
        and len(bi_b4_texts) == n_items
    )
    bi_b1_lex_scores = [float(score_mmvet_lexical_proxy(bi_b1_texts[i], str(mmvet_subset[i]["answer"]))) for i in range(n_items)] if has_bi and bi_b1_texts is not None else []
    bi_b4_lex_scores = [float(score_mmvet_lexical_proxy(bi_b4_texts[i], str(mmvet_subset[i]["answer"]))) for i in range(n_items)] if has_bi and bi_b4_texts is not None else []

    want_judge = mmvet_scorer in ("both", "llm_judge")
    b1_j_recs: list[dict[str, Any]] = []
    b4_j_recs: list[dict[str, Any]] = []
    bi_b1_j_recs: list[dict[str, Any]] = []
    bi_b4_j_recs: list[dict[str, Any]] = []
    judge_wall_s = 0.0
    judge_available = bool(want_judge and judge is not None and judge.available)

    if want_judge and judge is not None:
        t_j0 = time.perf_counter()
        for i, it in enumerate(mmvet_subset):
            q_s, gt_s = str(it.get("question", "")), str(it["answer"])
            b1_j_recs.append(judge.score(q_s, gt_s, b1_texts[i]))
            b4_j_recs.append(judge.score(q_s, gt_s, b4_texts[i]))
            if has_bi and bi_b1_texts is not None and bi_b4_texts is not None:
                bi_b1_j_recs.append(judge.score(q_s, gt_s, bi_b1_texts[i]))
                bi_b4_j_recs.append(judge.score(q_s, gt_s, bi_b4_texts[i]))
        judge_wall_s = round(time.perf_counter() - t_j0, 2)

    llm_judge_summary: dict[str, Any] | None = None
    b1_j_pct = b4_j_pct = delta_j_pct = None
    if want_judge:
        if judge_available and b1_j_recs:
            b1_j_vals = [float(r["score"]) for r in b1_j_recs if r.get("parse_ok") and r.get("score") is not None]
            b4_j_vals = [float(r["score"]) for r in b4_j_recs if r.get("parse_ok") and r.get("score") is not None]
            b1_j_pct = round(100.0 * sum(b1_j_vals) / max(1, len(b1_j_vals)), 2) if b1_j_vals else None
            b4_j_pct = round(100.0 * sum(b4_j_vals) / max(1, len(b4_j_vals)), 2) if b4_j_vals else None
            delta_j_pct = round(b4_j_pct - b1_j_pct, 2) if (b1_j_pct is not None and b4_j_pct is not None) else None
            b1_ok_n = sum(1 for r in b1_j_recs if r.get("parse_ok"))
            b4_ok_n = sum(1 for r in b4_j_recs if r.get("parse_ok"))
            llm_judge_summary = {
                "scorer_type": MMVET_SCORER_LLM_JUDGE_LOCAL,
                "available": True,
                "judge_model_id": judge.judge_model_id if judge is not None else "unknown",
                "judge_backend": judge.backend if judge is not None else "unknown",
                "fallback_to_lexical": bool(getattr(judge, "fallback_to_lexical", False)),
                "b1_mmvet_score_pct": b1_j_pct,
                "b4_mmvet_score_pct": b4_j_pct,
                "b4_vs_b1_delta_pct": delta_j_pct,
                "b1_parse_ok_pct": round(100.0 * b1_ok_n / max(1, n_items), 2),
                "b4_parse_ok_pct": round(100.0 * b4_ok_n / max(1, n_items), 2),
                "b1_parse_fail_count": n_items - b1_ok_n,
                "b4_parse_fail_count": n_items - b4_ok_n,
                "b1_fallback_count": sum(1 for r in b1_j_recs if r.get("fallback_used")),
                "b4_fallback_count": sum(1 for r in b4_j_recs if r.get("fallback_used")),
                "judge_wall_seconds": judge_wall_s,
            }
        else:
            llm_judge_summary = {
                "scorer_type": MMVET_SCORER_LLM_JUDGE_LOCAL,
                "available": False,
                "judge_model_id": judge.judge_model_id if judge is not None else "unavailable_offline",
                "judge_backend": judge.backend if judge is not None else "unavailable_offline",
                "b1_mmvet_score_pct": None,
                "b4_mmvet_score_pct": None,
                "b4_vs_b1_delta_pct": None,
                "judge_wall_seconds": judge_wall_s,
            }

    use_judge_primary = bool(want_judge and judge_available and b1_j_pct is not None and b4_j_pct is not None and delta_j_pct is not None)
    primary_scorer_type = MMVET_SCORER_LLM_JUDGE_LOCAL if use_judge_primary else MMVET_SCORER_LEXICAL_PROXY
    primary_b1_pct = b1_j_pct if use_judge_primary and b1_j_pct is not None else b1_lex_pct
    primary_b4_pct = b4_j_pct if use_judge_primary and b4_j_pct is not None else b4_lex_pct
    primary_delta_pct = delta_j_pct if use_judge_primary and delta_j_pct is not None else delta_lex_pct

    tok_match_pcts = [_token_match_pct(b1_tok_ids[i], b4_tok_ids[i]) for i in range(n_items)]
    exact_seq_pct = round(100.0 * sum(b1_tok_ids[i] == b4_tok_ids[i] for i in range(n_items)) / max(1, n_items), 2)

    bi_section: dict[str, Any] | None = None
    if has_bi and bi_b1_texts is not None and bi_b1_tok_ids is not None and bi_b4_texts is not None and bi_b4_tok_ids is not None:
        bi_b1_lex_pct = round(100.0 * sum(bi_b1_lex_scores) / max(1, n_items), 2)
        bi_b4_lex_pct = round(100.0 * sum(bi_b4_lex_scores) / max(1, n_items), 2)
        bi_tok_matches = [_token_match_pct(bi_b1_tok_ids[i], bi_b4_tok_ids[i]) for i in range(n_items)]
        bi_vs_cb_tok_matches = [_token_match_pct(bi_b1_tok_ids[i], b1_tok_ids[i]) for i in range(n_items)]
        bi_section = {
            "batch_invariant_decode": True,
            "batch_invariant_gemm_calls_b1": int(bi_gemm_calls_b1),
            "batch_invariant_gemm_calls_b4": int(bi_gemm_calls_b4),
            "bi_b4_vs_b1_exact_text_match_pct": round(100.0 * sum(a == b for a, b in zip(bi_b1_texts, bi_b4_texts)) / max(1, n_items), 2),
            "bi_b4_vs_b1_exact_token_seq_match_pct": round(100.0 * sum(a == b for a, b in zip(bi_b1_tok_ids, bi_b4_tok_ids)) / max(1, n_items), 2),
            "bi_b4_vs_b1_mean_token_match_pct": round(sum(bi_tok_matches) / max(1, n_items), 2),
            "bi_b1_vs_cublas_b1_exact_text_match_pct": round(100.0 * sum(a == b for a, b in zip(bi_b1_texts, b1_texts)) / max(1, n_items), 2),
            "bi_b1_vs_cublas_b1_mean_token_match_pct": round(sum(bi_vs_cb_tok_matches) / max(1, n_items), 2),
            "self_consistency_b1_to_b4": bi_self_consistency,
            "lexical_proxy": {
                "scorer_type": MMVET_SCORER_LEXICAL_PROXY,
                "bi_b1_mmvet_score_pct": bi_b1_lex_pct,
                "bi_b4_mmvet_score_pct": bi_b4_lex_pct,
                "bi_b4_vs_b1_delta_pct": round(bi_b4_lex_pct - bi_b1_lex_pct, 2),
                "bi_b1_vs_cublas_b1_delta_pct": round(bi_b1_lex_pct - b1_lex_pct, 2),
                "bi_b4_vs_cublas_b1_delta_pct": round(bi_b4_lex_pct - b1_lex_pct, 2),
            },
        }
        if want_judge:
            if judge_available and bi_b1_j_recs and bi_b4_j_recs:
                bi_b1_j_vals = [float(r["score"]) for r in bi_b1_j_recs if r.get("parse_ok") and r.get("score") is not None]
                bi_b4_j_vals = [float(r["score"]) for r in bi_b4_j_recs if r.get("parse_ok") and r.get("score") is not None]
                bi_b1_j_pct = round(100.0 * sum(bi_b1_j_vals) / max(1, len(bi_b1_j_vals)), 2) if bi_b1_j_vals else None
                bi_b4_j_pct = round(100.0 * sum(bi_b4_j_vals) / max(1, len(bi_b4_j_vals)), 2) if bi_b4_j_vals else None
                bi_b1_ok_n = sum(1 for r in bi_b1_j_recs if r.get("parse_ok"))
                bi_b4_ok_n = sum(1 for r in bi_b4_j_recs if r.get("parse_ok"))
                bi_section["llm_judge"] = {
                    "scorer_type": MMVET_SCORER_LLM_JUDGE_LOCAL,
                    "available": True,
                    "judge_model_id": judge.judge_model_id if judge is not None else "unknown",
                    "fallback_to_lexical": bool(getattr(judge, "fallback_to_lexical", False)),
                    "bi_b1_mmvet_score_pct": bi_b1_j_pct,
                    "bi_b4_mmvet_score_pct": bi_b4_j_pct,
                    "bi_b4_vs_b1_delta_pct": round(bi_b4_j_pct - bi_b1_j_pct, 2) if (bi_b1_j_pct is not None and bi_b4_j_pct is not None) else None,
                    "bi_b1_vs_cublas_b1_delta_pct": round(bi_b1_j_pct - b1_j_pct, 2) if (bi_b1_j_pct is not None and b1_j_pct is not None) else None,
                    "bi_b4_vs_cublas_b1_delta_pct": round(bi_b4_j_pct - b1_j_pct, 2) if (bi_b4_j_pct is not None and b1_j_pct is not None) else None,
                    "bi_b1_parse_ok_pct": round(100.0 * bi_b1_ok_n / max(1, n_items), 2),
                    "bi_b4_parse_ok_pct": round(100.0 * bi_b4_ok_n / max(1, n_items), 2),
                    "bi_b1_parse_fail_count": n_items - bi_b1_ok_n,
                    "bi_b4_parse_fail_count": n_items - bi_b4_ok_n,
                }
            else:
                bi_section["llm_judge"] = {
                    "scorer_type": MMVET_SCORER_LLM_JUDGE_LOCAL,
                    "available": False,
                    "judge_model_id": judge.judge_model_id if judge is not None else "unavailable_offline",
                    "bi_b1_mmvet_score_pct": None,
                    "bi_b4_mmvet_score_pct": None,
                    "bi_b4_vs_b1_delta_pct": None,
                }

    items_out: list[dict[str, Any]] = []
    for i, it in enumerate(mmvet_subset):
        b1_p_sc = float(b1_j_recs[i]["score"]) if (use_judge_primary and i < len(b1_j_recs) and b1_j_recs[i].get("score") is not None) else b1_lex_scores[i]
        b4_p_sc = float(b4_j_recs[i]["score"]) if (use_judge_primary and i < len(b4_j_recs) and b4_j_recs[i].get("score") is not None) else b4_lex_scores[i]
        row: dict[str, Any] = {
            "id": it.get("question_id", it.get("id", f"mmvet_{i}")),
            "capability": it.get("capability", ""),
            "question": str(it.get("question", "")),
            "expected": str(it["answer"]),
            "scorer_type": primary_scorer_type,
            "b1_score": b1_p_sc,
            "b4_score": b4_p_sc,
            "b1_lexical_score": b1_lex_scores[i],
            "b4_lexical_score": b4_lex_scores[i],
            "b1_degenerate": b1_degen[i],
            "b4_degenerate": b4_degen[i],
            "b1_tokens": len(b1_tok_ids[i]),
            "b4_tokens": len(b4_tok_ids[i]),
            "b1_think_closed": "</think>" in b1_texts[i].lower(),
            "b4_think_closed": "</think>" in b4_texts[i].lower(),
            "b1_b4_exact_match": b1_texts[i] == b4_texts[i],
            "b1_tail": b1_texts[i][-160:],
            "b4_tail": b4_texts[i][-160:],
        }
        if judge_available and i < len(b1_j_recs) and i < len(b4_j_recs):
            row.update({
                "judge_model_id": b1_j_recs[i].get("judge_model_id"),
                "b1_llm_judge_score": b1_j_recs[i].get("score"),
                "b4_llm_judge_score": b4_j_recs[i].get("score"),
                "b1_llm_judge_raw": b1_j_recs[i].get("raw_judge_output", ""),
                "b4_llm_judge_raw": b4_j_recs[i].get("raw_judge_output", ""),
                "b1_llm_judge_parse_ok": b1_j_recs[i].get("parse_ok"),
                "b4_llm_judge_parse_ok": b4_j_recs[i].get("parse_ok"),
            })
        if has_bi and bi_b1_texts is not None and bi_b1_tok_ids is not None and bi_b4_texts is not None and bi_b4_tok_ids is not None:
            row.update({
                "bi_b1_tokens": len(bi_b1_tok_ids[i]),
                "bi_b4_tokens": len(bi_b4_tok_ids[i]),
                "bi_b1_b4_exact_match": bi_b1_texts[i] == bi_b4_texts[i],
                "bi_b1_b4_exact_token_seq": bi_b1_tok_ids[i] == bi_b4_tok_ids[i],
                "bi_b1_b4_token_match_pct": round(_token_match_pct(bi_b1_tok_ids[i], bi_b4_tok_ids[i]), 2),
                "bi_b1_lexical_score": bi_b1_lex_scores[i],
                "bi_b4_lexical_score": bi_b4_lex_scores[i],
                "bi_b1_tail": bi_b1_texts[i][-160:],
                "bi_b4_tail": bi_b4_texts[i][-160:],
            })
            if judge_available and i < len(bi_b1_j_recs) and i < len(bi_b4_j_recs):
                row.update({
                    "bi_b1_llm_judge_score": bi_b1_j_recs[i].get("score"),
                    "bi_b4_llm_judge_score": bi_b4_j_recs[i].get("score"),
                    "bi_b1_llm_judge_raw": bi_b1_j_recs[i].get("raw_judge_output", ""),
                    "bi_b4_llm_judge_raw": bi_b4_j_recs[i].get("raw_judge_output", ""),
                })
        items_out.append(row)

    payload: dict[str, Any] = {
        "num_items": n_items,
        "total_available_items": int(total_available_items),
        "batch_size": 4,
        "max_ar_tokens": int(max_ar_tokens),
        "mmvet_scorer_mode": mmvet_scorer,
        "scorer_type": primary_scorer_type,
        "judge_model_id": (llm_judge_summary.get("judge_model_id") if llm_judge_summary is not None else None),
        "b1_mmvet_score_pct": primary_b1_pct,
        "b4_mmvet_score_pct": primary_b4_pct,
        "b4_vs_b1_delta_pct": primary_delta_pct,
        "b1_mmvet_lexical_proxy_pct": b1_lex_pct,
        "b4_mmvet_lexical_proxy_pct": b4_lex_pct,
        "b4_vs_b1_lexical_proxy_delta_pct": delta_lex_pct,
        "b1_mmvet_llm_judge_pct": b1_j_pct,
        "b4_mmvet_llm_judge_pct": b4_j_pct,
        "b4_vs_b1_llm_judge_delta_pct": delta_j_pct,
        "lexical_proxy": {
            "scorer_type": MMVET_SCORER_LEXICAL_PROXY,
            "b1_mmvet_score_pct": b1_lex_pct,
            "b4_mmvet_score_pct": b4_lex_pct,
            "b4_vs_b1_delta_pct": delta_lex_pct,
            "b1_degenerate_count": sum(b1_degen),
            "b4_degenerate_count": sum(b4_degen),
        },
        "llm_judge": llm_judge_summary,
        "b1_think_closed_pct": round(100.0 * sum("</think>" in t.lower() for t in b1_texts) / max(1, len(b1_texts)), 1),
        "b4_think_closed_pct": round(100.0 * sum("</think>" in t.lower() for t in b4_texts) / max(1, len(b4_texts)), 1),
        "b4_vs_b1_exact_text_match_pct": round(100.0 * sum(a == b for a, b in zip(b1_texts, b4_texts)) / max(1, n_items), 1),
        "b4_vs_b1_exact_token_seq_match_pct": exact_seq_pct,
        "b4_vs_b1_mean_token_match_pct": round(sum(tok_match_pcts) / max(1, len(tok_match_pcts)), 2),
        "items": items_out,
    }
    if bi_section is not None:
        payload["batch_invariant"] = bi_section
    return payload


def run_validation(
    model_dir: Path,
    output_dir: Path,
    steps: int = 20,
    bench_dir: Path | None = None,
    mmvet_items_count: int | None = None,
    mmvet_max_ar_tokens: int = 384,
    *,
    mmvet_max_questions: int = 0,
    mmvet_scorer: str = "both",
    include_batch_invariant: bool = False,
    judge_model_dir: Path | None = None,
    mmvet_only: bool = False,
) -> dict:
    import numpy as np
    import torch

    if mmvet_scorer not in ("both", "llm_judge", "lexical_proxy"):
        raise ValueError(f"unsupported mmvet_scorer: {mmvet_scorer!r} (expected 'both', 'llm_judge', or 'lexical_proxy')")

    device = torch.device("cuda:0")
    output_dir.mkdir(parents=True, exist_ok=True)
    dit_prompt = "A serene wooden cabin beside an alpine lake at golden hour, realistic photography."
    ar_prompt_1 = "Explain briefly why virtual memory paging eliminates external fragmentation in GPU serving."
    ar_prompt_2 = "List three benefits of overlapping PCIe host-to-device transfers with transformer compute."

    eff_mmvet_limit = _resolve_mmvet_question_limit(mmvet_max_questions=mmvet_max_questions, mmvet_items_count=mmvet_items_count)
    report: dict[str, Any] = {
        "schema": "morphserve.phase1.module4.v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(model_dir),
        "steps": steps,
        "mmvet_config": {
            "max_questions": eff_mmvet_limit,
            "max_ar_tokens": int(mmvet_max_ar_tokens),
            "mmvet_scorer": mmvet_scorer,
            "include_batch_invariant": bool(include_batch_invariant),
            "judge_model_dir": str(judge_model_dir) if judge_model_dir is not None else None,
            "mmvet_only": bool(mmvet_only),
        },
    }

    t_load0 = time.perf_counter()
    pipeline = load_bagel_pipeline(model_dir, device_index=0)
    interceptor = BagelExecutionInterceptor.for_pipeline(pipeline)
    report["load_seconds"] = round(time.perf_counter() - t_load0, 2)

    batched_scaling: list[dict[str, Any]] = []
    policy_results: list[dict[str, Any]] = []
    strict_curve_rows: list[dict[str, Any]] = []
    t2_stack: dict[str, Any] | None = None
    ar_ref_tokens: dict[str, list[int]] = {}
    b2_ref_tokens: dict[str, list[int]] = {}
    ref_dit_img = None
    ref_dit_sha = ""
    unloaded_ar_p50_ms = 51.0
    layer_p50 = 10.5
    slo_15x = 76.5
    slo_20x = 102.0
    slo_25x = 128.0
    slo_30x = 153.5

    if not mmvet_only:
        dit_main_ctx = bagel_prepare_text_ctx(pipeline, dit_prompt)
        dit_cfg_img_ctx = bagel_prepare_text_ctx(pipeline, dit_prompt)
        ar_base_1 = bagel_prepare_text_ctx(pipeline, ar_prompt_1)
        ar_base_2 = bagel_prepare_text_ctx(pipeline, ar_prompt_2)

        # ==================== 1. Solo Unloaded Baselines & `[B, D]` Batched AR Scaling ====================
        _ = _run_dit_nosync(pipeline, dit_main_ctx, None, dit_cfg_img_ctx, dit_prompt, steps=4, seed=52)
        for w_b in (1, 2, 4):
            _drain_ar_tasks(pipeline, [_make_ar_task(pipeline, ar_base_1 if bi % 2 == 0 else ar_base_2, f"w_{bi}", 4, 60.0) for bi in range(w_b)])

        ar_solo_tpot_all: list[float] = []
        for rid, base_c in (("ar1", ar_base_1), ("ar2", ar_base_2)):
            task = _make_ar_task(pipeline, base_c, rid, max_tokens=32, tpot_slo_ms=60.0)
            _drain_ar_tasks(pipeline, [task])
            ar_ref_tokens[rid] = list(task.generated_token_ids)
            ar_solo_tpot_all.extend(task.inter_token_latencies_ms())

        b1_step_ms = b1_agg_tps = 0.0
        for b_width in (1, 2, 4, 8):
            interceptor.reset_ar_telemetry()
            b_tasks = [_make_ar_task(pipeline, ar_base_1 if bi % 2 == 0 else ar_base_2, f"b{b_width}_{bi}", 24, 80.0) for bi in range(b_width)]
            tb_ms = _drain_ar_tasks(pipeline, b_tasks)
            step_lat = b_tasks[0].inter_token_latencies_ms()
            p50_step = _pct(step_lat, 50)
            tot_toks = sum(len(t.generated_token_ids) for t in b_tasks)
            agg_tps = tot_toks / max(tb_ms / 1000.0, 1e-6)
            if b_width == 1:
                b1_step_ms, b1_agg_tps = max(p50_step, 1e-3), max(agg_tps, 1e-6)
            if b_width == 2:
                b2_ref_tokens["ar1"], b2_ref_tokens["ar2"] = list(b_tasks[0].generated_token_ids), list(b_tasks[1].generated_token_ids)
            matched_toks = sum(
                sum(1 for a, b in zip(t.generated_token_ids, ar_ref_tokens["ar1" if bi % 2 == 0 else "ar2"][: len(t.generated_token_ids)]) if a == b)
                for bi, t in enumerate(b_tasks)
            )
            batched_scaling.append({
                "batch_size": b_width, "step_p50_ms": p50_step, "step_p99_ms": _pct(step_lat, 99),
                "wall_ms": round(tb_ms, 2), "aggregate_tok_per_s": round(agg_tps, 2),
                "wall_throughput_speedup_x": round(agg_tps / max(b1_agg_tps, 1e-6), 2),
                "speedup_vs_serial_x": round((b_width * b1_step_ms) / max(p50_step, 1e-3), 2),
                "q1_fast_attn_calls": interceptor.ar_q1_fast_attn_calls,
                "greedy_token_match_pct": round(100.0 * matched_toks / max(tot_toks, 1), 2),
            })
        report["test0_batched_ar_scaling"] = batched_scaling

        unloaded_ar_p50_ms, unloaded_ar_p99_ms = _pct(ar_solo_tpot_all, 50), _pct(ar_solo_tpot_all, 99)
        solo_ar_step_by_width = {int(r["batch_size"]): float(r["step_p50_ms"]) for r in batched_scaling}
        solo_ar_step_by_width.setdefault(1, float(unloaded_ar_p50_ms))

        solo_trials_ms: list[float] = []
        for _ in range(5):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            img_s = _run_dit_nosync(pipeline, dit_main_ctx, None, dit_cfg_img_ctx, dit_prompt, steps=steps, seed=52)
            torch.cuda.synchronize()
            solo_trials_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            if ref_dit_img is None:
                ref_dit_img, ref_dit_sha = img_s, _pil_sha256(img_s)
        solo_dit_ms = float(np.median(solo_trials_ms))
        solo_dit_iqr_ms = round(float(np.percentile(solo_trials_ms, 75) - np.percentile(solo_trials_ms, 25)), 2)

        cal_sched = UnifiedPreemptiveScheduler(pipeline, mode="layer_chunk", tpot_slo_ms=max(40.0, 2.0 * unloaded_ar_p50_ms))
        torch.cuda.synchronize()
        t_cal0 = time.perf_counter()
        with cal_sched.run_session():
            _ = _run_dit_nosync(pipeline, dit_main_ctx, None, dit_cfg_img_ctx, dit_prompt, steps=steps, seed=52)
        torch.cuda.synchronize()
        solo_dit_instrumented_ms = round((time.perf_counter() - t_cal0) * 1000.0, 2)
        steady_steps = [x for x in cal_sched.step_times_ms if x > 150.0] or list(cal_sched.step_times_ms)
        step_mean = float(np.mean(steady_steps))
        layer_p50 = _pct(list(cal_sched.layer_times_ms), 50)
        min_1layer_slo_ms = round(layer_p50 + unloaded_ar_p50_ms + 6.0, 1)
        slo_15x = round(max(1.5 * unloaded_ar_p50_ms, min_1layer_slo_ms), 1)
        slo_20x = round(max(2.0 * unloaded_ar_p50_ms, min_1layer_slo_ms + 6.0), 1)
        slo_25x = round(max(2.5 * unloaded_ar_p50_ms, slo_20x + 8.0), 1)
        slo_30x = round(max(3.0 * unloaded_ar_p50_ms, slo_25x + 8.0), 1)

        report["solo_baselines"] = {
            "unloaded_ar_tpot_p50_ms": unloaded_ar_p50_ms, "unloaded_ar_tpot_p99_ms": unloaded_ar_p99_ms,
            "raw_slo_15x_ms": round(1.5 * unloaded_ar_p50_ms, 1), "min_atomic_1layer_slo_ms": min_1layer_slo_ms,
            "slo_15x_ms": slo_15x, "slo_20x_ms": slo_20x, "slo_25x_ms": slo_25x, "slo_30x_ms": slo_30x,
            "ar1_ref_len": len(ar_ref_tokens["ar1"]), "ar2_ref_len": len(ar_ref_tokens["ar2"]),
            "solo_dit_512_ms": round(solo_dit_ms, 2), "solo_dit_512_iqr_ms": solo_dit_iqr_ms,
            "solo_dit_512_trials_ms": solo_trials_ms, "solo_dit_512_instrumented_ms": solo_dit_instrumented_ms,
            "solo_dit_sha256": ref_dit_sha, "dit_cfg_step_mean_ms": round(step_mean, 2),
            "dit_cfg_step_cv_pct": round(100.0 * float(np.std(steady_steps)) / max(step_mean, 1e-6), 2),
            "dit_layer_p50_ms": layer_p50,
            "dit_ema_layer_cfg_ms": round(float(cal_sched.ema_layer_ms), 2),
            "dit_ema_layer_nocfg_ms": round(float(cal_sched.ema_layer_ms_nocfg), 2) if cal_sched.ema_layer_ms_nocfg is not None else None,
        }
        del cal_sched

        # ==================== 2. Policy Comparison + Strict TPOT SLO Curve ====================
        def _eval_mixed_run(
            label: str, mode: str, slo_ms: float, *, arrive_offsets_ms: tuple[float, float] = (400.0, 2500.0), return_raw_tpots: bool = False
        ) -> Any:
            sched = UnifiedPreemptiveScheduler(
                pipeline, mode=mode, tpot_slo_ms=slo_ms, guard_ms=12.0,
                init_layer_ms=max(layer_p50, 5.0), init_ar_step_ms=max(unloaded_ar_p50_ms, 5.0), max_ar_tokens_per_yield=1,
            )
            t_ar1 = _make_ar_task(pipeline, ar_base_1, "ar1", max_tokens=20, tpot_slo_ms=slo_ms)
            t_ar2 = _make_ar_task(pipeline, ar_base_2, "ar2", max_tokens=20, tpot_slo_ms=slo_ms)
            sched.schedule_ar_arrival(arrive_offsets_ms[0], t_ar1)
            sched.schedule_ar_arrival(arrive_offsets_ms[1], t_ar2)

            torch.cuda.synchronize()
            tw0 = time.perf_counter()
            with sched.run_session():
                img = _run_dit_nosync(pipeline, dit_main_ctx, None, dit_cfg_img_ctx, dit_prompt, steps=steps, seed=52)
                dit_end_s = time.perf_counter()
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    sched.drain_remaining_ar_tasks()
            torch.cuda.synchronize()
            total_wall_ms, dit_wall_ms = (time.perf_counter() - tw0) * 1000.0, (dit_end_s - tw0) * 1000.0

            sha = _pil_sha256(img)
            all_tpots = t_ar1.inter_token_latencies_ms() + t_ar2.inter_token_latencies_ms()
            solo_ar_equiv_ms = sum(cnt * solo_ar_step_by_width.get(w, float(unloaded_ar_p50_ms)) for w, cnt in sched.ar_batch_width_step_counts.items())
            if solo_ar_equiv_ms <= 0.0 and sched.ar_steps_executed > 0:
                solo_ar_equiv_ms = float(sched.ar_steps_executed) * float(unloaded_ar_p50_ms)
            pure_overhead_ms = total_wall_ms - solo_dit_ms - solo_ar_equiv_ms
            g1, g2 = list(t_ar1.generated_token_ids), list(t_ar2.generated_token_ids)
            r1_b1, r2_b1 = ar_ref_tokens["ar1"][: len(g1)], ar_ref_tokens["ar2"][: len(g2)]
            r1_b2, r2_b2 = (b2_ref_tokens.get("ar1") or [])[: len(g1)], (b2_ref_tokens.get("ar2") or [])[: len(g2)]
            used_b2 = sched.max_microbatch_size >= 2
            m1_b1, m2_b1 = sum(a == b for a, b in zip(g1, r1_b1)), sum(a == b for a, b in zip(g2, r2_b1))
            m1_b2 = sum(a == b for a, b in zip(g1, r1_b2)) if r1_b2 else 0
            m2_b2 = sum(a == b for a, b in zip(g2, r2_b2)) if r2_b2 else 0
            m1_best, m2_best = (max(m1_b1, m1_b2) if used_b2 else m1_b1), (max(m2_b1, m2_b2) if used_b2 else m2_b1)

            ar2_first = t_ar2.token_timestamps_s[0] if t_ar2.token_timestamps_s else float("inf")
            ar1_last = t_ar1.token_timestamps_s[-1] if t_ar1.token_timestamps_s else -1.0
            n_ar1_pre = sum(1 for ts in t_ar1.token_timestamps_s if ts < ar2_first - 1e-6)
            n_ar2_in = sum(1 for ts in t_ar2.token_timestamps_s if ts <= ar1_last + 1e-6)
            res_row = {
                "policy": label, "mode": mode, "tpot_slo_ms": slo_ms,
                "adaptive_chunk_layers": sched.compute_adaptive_chunk_layers(slo_ms),
                "yield_count": sched.yield_count, "batched_ar_yields": sched.batched_ar_yields,
                "max_microbatch_size": sched.max_microbatch_size, "ar_steps_executed": sched.ar_steps_executed,
                "ar_ttft_max_ms": round(max(t_ar1.ttft_ms(), t_ar2.ttft_ms()), 2),
                "ar_tpot_p50_ms": _pct(all_tpots, 50), "ar_tpot_p95_ms": _pct(all_tpots, 95),
                "ar_tpot_p99_ms": _pct(all_tpots, 99), "ar_tpot_max_ms": round(max(all_tpots) if all_tpots else 0.0, 2),
                "tpot_slo_attainment_pct": round(100.0 * sum(1 for x in all_tpots if x <= slo_ms) / max(len(all_tpots), 1), 1),
                "dit_wall_ms": round(dit_wall_ms, 2), "total_wall_ms": round(total_wall_ms, 2),
                "ar_compute_ms": round(sched.ar_compute_total_ms, 2), "solo_ar_equiv_ms": round(solo_ar_equiv_ms, 2),
                "dit_stream_delta_ms": round(total_wall_ms - solo_dit_ms - sched.ar_compute_total_ms, 2),
                "ar_interleave_inflation_ms": round(sched.ar_compute_total_ms - solo_ar_equiv_ms, 2),
                "ema_layer_cfg_ms": round(float(sched.ema_layer_ms), 2),
                "ema_layer_nocfg_ms": round(float(sched.ema_layer_ms_nocfg), 2) if sched.ema_layer_ms_nocfg is not None else None,
                "switching_overhead_ms": round(pure_overhead_ms, 2),
                "switching_overhead_pct": round(100.0 * pure_overhead_ms / max(solo_dit_ms, 1.0), 2),
                "dit_bit_exact": sha == ref_dit_sha,
                "ar1_bit_exact": bool((len(g1) > 0 and g1 == r1_b1) or (used_b2 and bool(r1_b2) and g1 == r1_b2)),
                "ar2_bit_exact": bool((len(g2) > 0 and g2 == r2_b1) or (used_b2 and bool(r2_b2) and g2 == r2_b2)),
                "ar1_greedy_token_match_pct": round(100.0 * m1_best / max(len(g1), 1), 2),
                "ar2_greedy_token_match_pct": round(100.0 * m2_best / max(len(g2), 1), 2),
                "greedy_token_match_pct": round(100.0 * (m1_best + m2_best) / max(len(g1) + len(g2), 1), 2),
                "staggered_b2": used_b2 and (0 < n_ar1_pre < len(g1)),
                "ar1_pre_b2_exact": g1[:n_ar1_pre] == ar_ref_tokens["ar1"][:n_ar1_pre],
                "ar2_b2_prefix_exact": bool(
                    n_ar2_in == 0 or g2[:n_ar2_in] == ar_ref_tokens["ar2"][:n_ar2_in]
                    or (bool(b2_ref_tokens.get("ar2")) and g2[:n_ar2_in] == b2_ref_tokens["ar2"][:n_ar2_in])
                ),
            }
            del img, t_ar1, t_ar2, sched
            gc.collect()
            torch.cuda.empty_cache()
            return (res_row, all_tpots) if return_raw_tpots else res_row

        def _eval_mixed_trials(label: str, mode: str, slo_ms: float, *, num_trials: int = 5, arrive_offsets_ms: tuple[float, float] = (500.0, 2100.0)) -> dict:
            return _aggregate_mixed_trials(
                [_eval_mixed_run(label, mode, slo_ms, arrive_offsets_ms=arrive_offsets_ms) for _ in range(num_trials)],
                num_trials=num_trials,
            )

        policies = [
            ("non_preemptive_fcfs", "non_preemptive", slo_20x),
            ("step_preemptive", "step_preemptive", slo_20x),
            ("morphserve_layer_chunk_15x", "layer_chunk", slo_15x),
            ("morphserve_layer_chunk_20x", "layer_chunk", slo_20x),
            ("morphserve_layer_chunk_25x", "layer_chunk", slo_25x),
            ("morphserve_layer_chunk_30x", "layer_chunk", slo_30x),
        ]
        policy_results = [_eval_mixed_trials(label, mode, slo_ms, num_trials=5) for label, mode, slo_ms in policies]
        report["test1_policy_comparison"] = policy_results

        strict_tiers_ms = sorted({round(max(min_1layer_slo_ms + 4.0, t), 1) for t in (35.0, 45.0, 55.0, 65.0, 80.0, 100.0)})
        _, sp_b2_raw_tpots = _eval_mixed_run("step_preemptive_strict_b2_ref", "step_preemptive", strict_tiers_ms[0], arrive_offsets_ms=(450.0, 520.0), return_raw_tpots=True)
        for tier_ms in strict_tiers_ms:
            lc = _eval_mixed_trials(f"layer_chunk_strict_{int(tier_ms)}ms_b2", "layer_chunk", tier_ms, num_trials=3, arrive_offsets_ms=(450.0, 520.0))
            sp_att = round(100.0 * sum(1 for x in sp_b2_raw_tpots if x <= tier_ms) / max(len(sp_b2_raw_tpots), 1), 1)
            strict_curve_rows.append({
                "strict_tpot_slo_ms": tier_ms, "num_trials": lc["num_trials"], "adaptive_chunk_layers": lc["adaptive_chunk_layers"],
                "layer_chunk_attainment_pct": lc["tpot_slo_attainment_pct"],
                "layer_chunk_tpot_p50_ms": lc["ar_tpot_p50_ms"], "layer_chunk_tpot_p50_iqr_ms": lc["ar_tpot_p50_iqr_ms"],
                "layer_chunk_tpot_p99_ms": lc["ar_tpot_p99_ms"], "layer_chunk_tpot_p99_iqr_ms": lc["ar_tpot_p99_iqr_ms"],
                "layer_chunk_ttft_max_ms": lc["ar_ttft_max_ms"], "batched_ar_yields": lc["batched_ar_yields"],
                "max_microbatch_size": lc["max_microbatch_size"],
                "switching_overhead_pct": lc["switching_overhead_pct"], "switching_overhead_pct_iqr": lc["switching_overhead_pct_iqr"],
                "switching_overhead_trials_pct": lc["switching_overhead_trials_pct"],
                "step_preemptive_attainment_pct": sp_att, "step_preemptive_p50_within_tier_pct": sp_att,
                "dit_bit_exact": lc["dit_bit_exact"],
            })
        report["test1b_strict_tpot_slo_curve"] = strict_curve_rows
    else:
        ar_base_1 = bagel_prepare_text_ctx(pipeline, ar_prompt_1)
        ar_base_2 = bagel_prepare_text_ctx(pipeline, ar_prompt_2)
        for w_b in (1, 4):
            _drain_ar_tasks(pipeline, [_make_ar_task(pipeline, ar_base_1 if bi % 2 == 0 else ar_base_2, f"w_{bi}", 4, 60.0) for bi in range(w_b)])
        report["solo_baselines"] = {}

    # ==================== 2c. Live MM-Vet Downstream VQA Accuracy at B=1 vs B=4 (+ Batch-Invariant Arm) ====================
    bi_self_consistency: dict[str, Any] | None = None
    deferred_mmvet_args: tuple[dict[str, Any], Path | None] | None = None

    if bench_dir is not None and (bench_dir / "mmvet_questions.json").is_file():
        mmvet_raw = json.loads((bench_dir / "mmvet_questions.json").read_text(encoding="utf-8"))
        mmvet_valid = [it for it in mmvet_raw if it.get("image_path") and (bench_dir / str(it["image_path"])).is_file() and str(it.get("answer", "")).strip()]
        mmvet_subset = _select_mmvet_subset(mmvet_valid, eff_mmvet_limit)
        if mmvet_subset:
            b1_texts: list[str] = []
            b1_tok_ids: list[list[int]] = []
            b4_texts: list[str] = []
            b4_tok_ids: list[list[int]] = []
            bi_b1_texts: list[str] | None = [] if include_batch_invariant else None
            bi_b1_tok_ids: list[list[int]] | None = [] if include_batch_invariant else None
            bi_b4_texts: list[str] | None = [] if include_batch_invariant else None
            bi_b4_tok_ids: list[list[int]] | None = [] if include_batch_invariant else None
            bi_gemm_calls_b1 = 0
            bi_gemm_calls_b4 = 0
            prev_bi_flag = interceptor.batch_invariant_decode

            try:
                for wave_start in range(0, len(mmvet_subset), 4):
                    wave_items = mmvet_subset[wave_start : wave_start + 4]
                    wave_ctxs = [_prepare_vqa_ctx(pipeline, bench_dir / str(it["image_path"]), str(it["question"])) for it in wave_items]

                    if include_batch_invariant and bi_self_consistency is None and len(wave_ctxs) >= 4:
                        bi_self_consistency = _measure_batch_invariant_self_consistency(
                            pipeline, interceptor, wave_ctxs[:4], slo_ms=slo_20x, batch_sizes=(1, 2, 3, 4), max_decode_tokens=24
                        )
                        report["test0b_batch_invariant_self_consistency"] = bi_self_consistency

                    # Arm 1 & Arm 2: Stock cuBLAS B=1 and B=4
                    interceptor.set_batch_invariant_decode(False)
                    for j_m, ctx_m in enumerate(wave_ctxs):
                        tk1 = _make_ar_task(pipeline, ctx_m, f"mmvet_b1_{wave_start + j_m}", int(mmvet_max_ar_tokens), slo_20x)
                        _drain_ar_tasks(pipeline, [tk1])
                        b1_texts.append(pipeline.tokenizer.decode(tk1.generated_token_ids) if tk1.generated_token_ids else "")
                        b1_tok_ids.append(list(tk1.generated_token_ids))
                    wave_tasks = [_make_ar_task(pipeline, ctx_m, f"mmvet_b4_{wave_start + j_m}", int(mmvet_max_ar_tokens), slo_20x) for j_m, ctx_m in enumerate(wave_ctxs)]
                    _drain_ar_tasks(pipeline, wave_tasks)
                    for tk4 in wave_tasks:
                        b4_texts.append(pipeline.tokenizer.decode(tk4.generated_token_ids) if tk4.generated_token_ids else "")
                        b4_tok_ids.append(list(tk4.generated_token_ids))
                    del wave_tasks

                    # Arm 3 & Arm 4: Innovation 1 Batch-Invariant Decode B=1 and B=4
                    if include_batch_invariant and bi_b1_texts is not None and bi_b1_tok_ids is not None and bi_b4_texts is not None and bi_b4_tok_ids is not None:
                        interceptor.set_batch_invariant_decode(True)
                        interceptor.reset_ar_telemetry()
                        for j_m, ctx_m in enumerate(wave_ctxs):
                            tk_bi1 = _make_ar_task(pipeline, ctx_m, f"mmvet_bi_b1_{wave_start + j_m}", int(mmvet_max_ar_tokens), slo_20x)
                            _drain_ar_tasks(pipeline, [tk_bi1])
                            bi_b1_texts.append(pipeline.tokenizer.decode(tk_bi1.generated_token_ids) if tk_bi1.generated_token_ids else "")
                            bi_b1_tok_ids.append(list(tk_bi1.generated_token_ids))
                        bi_gemm_calls_b1 += int(interceptor.batch_invariant_gemm_calls)

                        interceptor.reset_ar_telemetry()
                        wave_bi_tasks = [_make_ar_task(pipeline, ctx_m, f"mmvet_bi_b4_{wave_start + j_m}", int(mmvet_max_ar_tokens), slo_20x) for j_m, ctx_m in enumerate(wave_ctxs)]
                        _drain_ar_tasks(pipeline, wave_bi_tasks)
                        for tk_bi4 in wave_bi_tasks:
                            bi_b4_texts.append(pipeline.tokenizer.decode(tk_bi4.generated_token_ids) if tk_bi4.generated_token_ids else "")
                            bi_b4_tok_ids.append(list(tk_bi4.generated_token_ids))
                        bi_gemm_calls_b4 += int(interceptor.batch_invariant_gemm_calls)
                        del wave_bi_tasks

                    del wave_ctxs
                    gc.collect()
                    torch.cuda.empty_cache()
            finally:
                interceptor.set_batch_invariant_decode(prev_bi_flag)

            if include_batch_invariant and bi_self_consistency is None:
                bi_self_consistency = _measure_batch_invariant_self_consistency(
                    pipeline, interceptor, [ar_base_1, ar_base_2, ar_base_1, ar_base_2], slo_ms=slo_20x, batch_sizes=(1, 2, 3, 4), max_decode_tokens=24
                )
                report["test0b_batch_invariant_self_consistency"] = bi_self_consistency

            resolved_judge_dir: Path | None = judge_model_dir
            if resolved_judge_dir is None:
                auto_dir, _auto_kind = resolve_local_llm_judge_dir(None)
                if auto_dir is not None:
                    resolved_judge_dir = auto_dir
            reuse_loaded_bagel_judge = (resolved_judge_dir is None) or (Path(resolved_judge_dir).resolve() == Path(model_dir).resolve())
            common_mmvet_kw: dict[str, Any] = {
                "mmvet_subset": mmvet_subset,
                "total_available_items": len(mmvet_valid),
                "max_ar_tokens": int(mmvet_max_ar_tokens),
                "mmvet_scorer": mmvet_scorer,
                "b1_texts": b1_texts,
                "b1_tok_ids": b1_tok_ids,
                "b4_texts": b4_texts,
                "b4_tok_ids": b4_tok_ids,
                "bi_b1_texts": bi_b1_texts,
                "bi_b1_tok_ids": bi_b1_tok_ids,
                "bi_b4_texts": bi_b4_texts,
                "bi_b4_tok_ids": bi_b4_tok_ids,
                "bi_gemm_calls_b1": bi_gemm_calls_b1,
                "bi_gemm_calls_b4": bi_gemm_calls_b4,
                "bi_self_consistency": bi_self_consistency,
            }
            if mmvet_scorer in ("both", "llm_judge") and reuse_loaded_bagel_judge:
                interceptor.set_batch_invariant_decode(False)
                inline_judge = LocalLLMJudge(
                    bagel_pipeline=pipeline,
                    judge_model_id=f"{model_dir.name}/qwen2.5-7b-und",
                    fallback_to_lexical=False,
                )
                report["test3_mmvet_batched_ar_accuracy"] = _build_mmvet_report_payload(**common_mmvet_kw, judge=inline_judge)
                inline_judge.close()
            elif mmvet_scorer in ("both", "llm_judge") and not reuse_loaded_bagel_judge:
                report["test3_mmvet_batched_ar_accuracy"] = _build_mmvet_report_payload(**common_mmvet_kw, judge=None)
                deferred_mmvet_args = (common_mmvet_kw, resolved_judge_dir)
            else:
                report["test3_mmvet_batched_ar_accuracy"] = _build_mmvet_report_payload(**common_mmvet_kw, judge=None)
            gc.collect()
            torch.cuda.empty_cache()

    if include_batch_invariant and bi_self_consistency is None:
        bi_self_consistency = _measure_batch_invariant_self_consistency(
            pipeline, interceptor, [ar_base_1, ar_base_2, ar_base_1, ar_base_2], slo_ms=slo_20x, batch_sizes=(1, 2, 3, 4), max_decode_tokens=24
        )
        report["test0b_batch_invariant_self_consistency"] = bi_self_consistency

    # ==================== 3. Full Single-GPU Stack Composition (M1 + M3 + M4) ====================
    if not mmvet_only:
        loopback = GpuInPlaceLoopback(pipeline)
        ref_u8 = torch.from_numpy(np.array(ref_dit_img.convert("RGB"), dtype=np.uint8, copy=True)).permute(2, 0, 1).to(device)
        turn1_ctx = deepcopy(dit_main_ctx)
        loopback.update_context_from_u8_gpu(turn1_ctx, ref_u8)
        turn1_cfg_text = cow_fork_context(turn1_ctx)
        edit_prompt = "Add warm glowing lights inside the cabin windows and a wooden rowboat at the dock."
        bagel_update_text_ctx(pipeline, turn1_ctx, edit_prompt)
        rebind_cow_prefix(turn1_ctx["past_key_values"], turn1_cfg_text["past_key_values"])
        turn1_cfg_img = bagel_prepare_text_ctx(pipeline, edit_prompt)

        ref_turn1_img = _run_dit_nosync(pipeline, turn1_ctx, turn1_cfg_text, turn1_cfg_img, edit_prompt, steps=12, seed=77)
        interceptor.enable_shared_prefix_cfg(min_shared_tokens=32, allow_cascade_split=True)
        SharedPrefixCache.clear_memo()
        with interceptor.shared_prefix_cfg_scope(reset_stats=True):
            _ = _run_dit_nosync(pipeline, turn1_ctx, turn1_cfg_text, turn1_cfg_img, edit_prompt, steps=2, seed=77)
        SharedPrefixCache.clear_memo()

        pager = LayerExpertPager(
            build_bagel_expert_partition(pipeline, role="generation", super_handle_mib=64, wrap_vae=True), numa_node=0
        )
        pager.offload_to_host_mirror()
        vmm = TriPoolVMM(
            device=0, super_pool_mib=16384, fine_kv_pool_mib=512, super_handle_mib=64,
            transient_va_gib=16, kv_va_gib=8, allow_overflow=False,
        )
        pager.bind_vmm(vmm, initial_alpha=0.5)

        vmm_warm_ar = _make_ar_task(pipeline, ar_base_1, "vmm_warm", max_tokens=4, tpot_slo_ms=slo_20x, vmm=vmm)
        vmm_warm_ar.kv_cache.prepare_fast_ar_decode(reserve_tokens=8)
        _drain_ar_tasks(pipeline, [vmm_warm_ar])
        vmm_warm_ar.kv_cache.close()

        vmm_solo_ar = _make_ar_task(pipeline, ar_base_1, "vmm_solo", max_tokens=24, tpot_slo_ms=slo_20x, vmm=vmm)
        vmm_solo_ar.kv_cache.prepare_fast_ar_decode(reserve_tokens=28)
        _drain_ar_tasks(pipeline, [vmm_solo_ar])
        vmm_solo_tpots = vmm_solo_ar.inter_token_latencies_ms()
        vmm_solo_p50_ms = _pct(vmm_solo_tpots, 50)
        report["solo_baselines"].update({
            "vmm_unloaded_ar_tpot_p50_ms": vmm_solo_p50_ms,
            "vmm_unloaded_ar_tpot_p99_ms": _pct(vmm_solo_tpots, 99),
            "vmm_ar_kv_step_overhead_ms": round(max(0.0, vmm_solo_p50_ms - unloaded_ar_p50_ms), 2),
            "vmm_solo_ar_bit_exact": vmm_solo_ar.generated_token_ids == ar_ref_tokens["ar1"][: len(vmm_solo_ar.generated_token_ids)],
            "vmm_solo_ar_allocated_regions": int(vmm_solo_ar.kv_cache.allocated_regions),
            "vmm_solo_ar_mapped_mib": round(float(vmm_solo_ar.kv_cache.mapped_bytes) / (1024.0**2), 2),
        })
        vmm_solo_ar.kv_cache.close()

        interceptor.reset_ar_telemetry()
        stack_sched = UnifiedPreemptiveScheduler(
            pipeline, mode="layer_chunk", tpot_slo_ms=slo_20x, guard_ms=12.0,
            init_layer_ms=max(layer_p50, 8.0), init_ar_step_ms=max(unloaded_ar_p50_ms, 5.0), pager=pager,
        )
        stack_ar = _make_ar_task(pipeline, ar_base_1, "ar1", max_tokens=16, tpot_slo_ms=slo_20x, vmm=vmm)
        stack_sched.schedule_ar_arrival(500.0, stack_ar)

        SharedPrefixCache.clear_memo()
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        with interceptor.shared_prefix_cfg_scope(reset_stats=True), stack_sched.run_session():
            stack_img = _run_dit_nosync(pipeline, turn1_ctx, turn1_cfg_text, turn1_cfg_img, edit_prompt, steps=12, seed=77)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                stack_sched.drain_remaining_ar_tasks()
        torch.cuda.synchronize()
        stack_wall_ms = (time.perf_counter() - ts0) * 1000.0
        st_vmm = vmm.stats_dict()

        t2_stack = {
            "total_wall_ms": round(stack_wall_ms, 2), "m1_alpha_start": 0.5,
            "m1_resident_after": vmm.expert_resident_count(pager.expert_id),
            "m1_transient_reclaimed": st_vmm["transient_mapped_handles_current"] == 0,
            "m1_overflow_creates": st_vmm["overflow_creates"],
            "m1_vmm_inplace_ar_appends": interceptor.ar_vmm_inplace_appends,
            "m3_shared_prefix_len": interceptor.last_shared_prefix_len,
            "m3_shared_triton_calls": interceptor.shared_attn_calls,
            "m4_yield_count": stack_sched.yield_count,
            "m4_ar_tpot_p99_ms": _pct(stack_ar.inter_token_latencies_ms(), 99),
            "m4_ar_ttft_ms": round(stack_ar.ttft_ms(), 2),
            "m4_ar_tokens_bit_exact": stack_ar.generated_token_ids == ar_ref_tokens["ar1"][: len(stack_ar.generated_token_ids)],
            **compute_ssim_rgb(ref_turn1_img, stack_img),
        }
        report["test2_full_m1_m3_m4_stack"] = t2_stack

        stack_ar.kv_cache.close()
        interceptor.uninstall()
        pager.close()
        vmm.shutdown()
        ref_dit_img = ref_turn1_img = stack_img = turn1_ctx = turn1_cfg_text = turn1_cfg_img = pipeline = None
    else:
        interceptor.uninstall()
        pipeline = None
    gc.collect()
    torch.cuda.empty_cache()

    if deferred_mmvet_args is not None:
        deferred_kw, eff_judge_dir = deferred_mmvet_args
        if eff_judge_dir is not None:
            ext_judge = LocalLLMJudge(model_dir=eff_judge_dir, fallback_to_lexical=False)
            try:
                report["test3_mmvet_batched_ar_accuracy"] = _build_mmvet_report_payload(**deferred_kw, judge=ext_judge)
            finally:
                ext_judge.close()

    mmvet_b = report.get("test3_mmvet_batched_ar_accuracy")
    mmvet_b_ok = (
        not isinstance(mmvet_b, dict)
        or (float(mmvet_b.get("b1_mmvet_score_pct", 0.0)) >= 25.0 and abs(float(mmvet_b.get("b4_vs_b1_delta_pct", 100.0))) <= 12.0)
    )
    bi_ok = True
    if include_batch_invariant:
        bi_sub = mmvet_b.get("batch_invariant") if isinstance(mmvet_b, dict) else None
        if isinstance(bi_sub, dict):
            bi_lex_delta = abs(float((bi_sub.get("lexical_proxy") or {}).get("bi_b4_vs_b1_delta_pct", 100.0)))
            bi_ok = bool(float(bi_sub.get("bi_b4_vs_b1_mean_token_match_pct", 0.0)) >= 99.0 and bi_lex_delta <= 1.0)
        elif isinstance(bi_self_consistency, dict) and bi_self_consistency.get("available"):
            bi_ok = bool(bi_self_consistency.get("all_b1_to_b4_decode_bit_exact", False))

    sb = report["solo_baselines"]
    if mmvet_only:
        has_mmvet_run = isinstance(mmvet_b, dict) and int(mmvet_b.get("num_items", 0)) > 0
        all_pass = bool(has_mmvet_run and mmvet_b_ok and bi_ok)
    else:
        fcfs_res, step_res, lc15_res, lc20_res = policy_results[0], policy_results[1], policy_results[2], policy_results[3]
        b4_row = next((r for r in batched_scaling if r["batch_size"] == 4), None)
        assert t2_stack is not None
        all_pass = (
            all(r["dit_bit_exact"] and bool(r.get("ar_parity_all_trials_ok", _trial_ar_exact_or_staggered_parity(r))) for r in policy_results)
            and (b4_row is not None and b4_row["speedup_vs_serial_x"] >= 1.5)
            and lc15_res["ar_ttft_max_ms"] < step_res["ar_ttft_max_ms"]
            and lc15_res["ar_tpot_p99_ms"] < step_res["ar_tpot_p99_ms"]
            and step_res["ar_ttft_max_ms"] < fcfs_res["ar_ttft_max_ms"]
            and lc20_res["tpot_slo_attainment_pct"] >= 90.0 and lc20_res["switching_overhead_pct"] <= 5.0
            and all(r["dit_bit_exact"] for r in strict_curve_rows)
            and any(r["max_microbatch_size"] >= 2 for r in strict_curve_rows)
            and sb.get("vmm_solo_ar_bit_exact", False) and sb.get("vmm_solo_ar_allocated_regions") == 28
            and float(sb.get("vmm_solo_ar_mapped_mib", 999.0)) <= 56.5 and mmvet_b_ok and bi_ok
            and t2_stack["m1_transient_reclaimed"] and t2_stack["m1_overflow_creates"] == 0
            and t2_stack["m1_vmm_inplace_ar_appends"] > 0 and t2_stack["m3_shared_triton_calls"] > 0
            and t2_stack["m4_yield_count"] > 0 and t2_stack["m4_ar_tokens_bit_exact"] and t2_stack["ssim"] >= 0.990
        )
    report["status"] = "ok" if all_pass else "check_failed"
    destroy_dist_if_initialized()
    out_path = write_json_report(output_dir / "module4-report.json", report)
    print(f"wrote {out_path}", flush=True)
    mmvet_b_summary = (
        {k: v for k, v in mmvet_b.items() if k != "items"}
        if isinstance(mmvet_b, dict) and len(mmvet_b.get("items") or []) > 48
        else mmvet_b
    )
    print(
        "MODULE4_SUMMARY=" + json.dumps({
            "status": report["status"], "solo": sb, "batched_ar": batched_scaling,
            "batch_invariant_self_consistency": bi_self_consistency,
            "policies": [
                {"policy": r["policy"], "ttft_max_ms": r["ar_ttft_max_ms"], "tpot_p50_ms": r["ar_tpot_p50_ms"],
                 "tpot_p99_ms": r["ar_tpot_p99_ms"], "slo_ok_pct": r["tpot_slo_attainment_pct"], "yields": r["yield_count"],
                 "overhead_pct": r["switching_overhead_pct"],
                 "bit_exact": r["dit_bit_exact"] and r["ar1_bit_exact"] and r["ar2_bit_exact"],
                 "greedy_token_match_pct": r["greedy_token_match_pct"]}
                for r in policy_results
            ],
            "strict_curve": strict_curve_rows, "mmvet_batched_ar": mmvet_b_summary, "full_stack": t2_stack,
        }, ensure_ascii=False),
        flush=True,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MorphServe Module 4 (Preemptive AR+DiT Scheduler) validation")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--bench-dir", type=Path, default=None)
    parser.add_argument(
        "--mmvet-max-questions",
        type=int,
        default=0,
        help="Maximum MM-Vet questions to evaluate (0 = ALL available questions in mmvet_questions.json, e.g. 218/218).",
    )
    parser.add_argument(
        "--mmvet-items",
        type=int,
        default=None,
        help="Backward-compatible alias for --mmvet-max-questions (used when --mmvet-max-questions is 0).",
    )
    parser.add_argument("--mmvet-max-tokens", type=int, default=384)
    parser.add_argument(
        "--mmvet-scorer",
        type=str,
        choices=("both", "llm_judge", "lexical_proxy"),
        default="both",
        help="MM-Vet scoring mode: 'both' (local open-weight LLM judge + hardened lexical proxy), 'llm_judge', or 'lexical_proxy'.",
    )
    parser.add_argument(
        "--judge-model-dir",
        type=Path,
        default=None,
        help="Optional local open-weight LLM judge directory (defaults to loaded BAGEL-7B-MoT Qwen2.5-7B language backbone).",
    )
    parser.add_argument(
        "--include-batch-invariant",
        action="store_true",
        default=False,
        help="Also run B=1 vs B=4 with batch_invariant_decode=True plus B=1..4 logit self-consistency and max logit diff vs cuBLAS.",
    )
    parser.add_argument(
        "--mmvet-only",
        action="store_true",
        default=False,
        help="Run only the MM-Vet (+ optional batch-invariant) evaluation arm without policy/stack sweeps.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return 0 if run_validation(
        args.model_dir,
        args.output_dir,
        steps=args.steps,
        bench_dir=args.bench_dir,
        mmvet_items_count=args.mmvet_items,
        mmvet_max_ar_tokens=args.mmvet_max_tokens,
        mmvet_max_questions=args.mmvet_max_questions,
        mmvet_scorer=args.mmvet_scorer,
        include_batch_invariant=args.include_batch_invariant,
        judge_model_dir=args.judge_model_dir,
        mmvet_only=args.mmvet_only,
    ).get("status") == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
