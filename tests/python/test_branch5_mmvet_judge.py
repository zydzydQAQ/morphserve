"""Unit tests for Branch 5: hardened MM-Vet lexical scorer, local open-weight LLM-as-a-Judge, and Module 4 Table-2 CLI/report wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from morphserve.bench.exactness import (
    ExactnessEvaluator,
    LocalLLMJudge,
    MMVET_SCORER_LEXICAL_PROXY,
    MMVET_SCORER_LLM_JUDGE_LOCAL,
    build_mmvet_judge_prompt,
    extract_mmvet_final_number,
    is_degenerate_mmvet_output,
    parse_mmvet_judge_score,
    score_mmvet_answer,
    score_mmvet_lexical_proxy,
    score_mmvet_with_llm_judge,
)
from morphserve.bench.interleaved_bench import InterleavedSession, InterleavedTurn
from morphserve.bench.validate_module4_preemption import (
    _build_mmvet_report_payload,
    _resolve_mmvet_question_limit,
    _select_mmvet_subset,
    build_arg_parser,
)


# ==================== 1. Hardened Deterministic Lexical Proxy (`v1_4`, `v1_100`, `<AND>/<OR>`) ====================


def test_mmvet_v1_4_rejects_arithmetic_operand_and_accepts_final_answer() -> None:
    """Defect #1 (`v1_4`): expected '7' MUST NOT match operand '7' in '7+2 is 9'."""
    assert score_mmvet_answer("7+2 is 9", "7") == 0.0
    assert score_mmvet_lexical_proxy("7+2 is 9", "7") == 0.0
    assert score_mmvet_lexical_proxy("7+2 is 9", "7<OR>=7") == 0.0
    assert score_mmvet_lexical_proxy("7 + 2 = 9", "7") == 0.0
    assert score_mmvet_lexical_proxy("7 + 2 = 9", "9") == 1.0

    # Real BAGEL-7B-MoT `v1_4` prediction from Stage-1 module4-report.json
    real_v1_4_pred = '<|im_start|>The answer to the second equation on the right, which is "7 + 2", is 9.'
    assert score_mmvet_answer(real_v1_4_pred, "7<OR>=7") == 0.0
    assert score_mmvet_lexical_proxy(real_v1_4_pred, "7") == 0.0
    assert extract_mmvet_final_number(real_v1_4_pred) == "9"

    # Self-corrected or explicit final numeric answer MUST still score 1.0
    assert score_mmvet_answer("7 + 2 is 9, wait no, the answer is 7", "7") == 1.0
    assert score_mmvet_lexical_proxy("7 + 2 is 9, wait no, the answer is 7", "7<OR>=7") == 1.0
    assert score_mmvet_lexical_proxy("7 + 2 = 9, so the final answer is \\boxed{7}.", "7") == 1.0
    assert score_mmvet_lexical_proxy("The cost of three bottles of Moet champagne is $344.97.", "344.97") == 1.0
    assert score_mmvet_lexical_proxy("There is one person sitting down in the image.", "one") == 1.0
    assert score_mmvet_lexical_proxy("two apples", "2<OR>two") == 1.0
    assert score_mmvet_lexical_proxy("<think>check</think> The slope is -5/4.", "-5/4") == 1.0

    # Unsolved arithmetic expression ("11-2=") must not match operands 11 or 2
    assert score_mmvet_lexical_proxy('The girl will write "11-2=" on the board.', "11") == 0.0
    assert score_mmvet_lexical_proxy('The girl will write "11-2=" on the board.', "2") == 0.0


def test_mmvet_v1_100_rejects_degenerate_repetitive_outputs() -> None:
    """Defect #2 (`v1_100` / `v1_172`): repetitive collapse MUST score 0.0."""
    assert is_degenerate_mmvet_output("00000000000000000000") is True
    assert score_mmvet_answer("00000000000000000000", "0") == 0.0
    assert score_mmvet_lexical_proxy("00000000000000000000", "0") == 0.0
    assert score_mmvet_lexical_proxy("00000000000000000000", "sample A") == 0.0

    # Real `v1_100` B=1 character collapse and B=4 token loop even when ground truth appeared earlier
    b1_collapse = "Comparing sample A and sample B: 174,000,000 " + ("0" * 80)
    b4_loop = "sample A " + (",00 \\" * 25)
    v1_172_loop = "Schindler's List " + ("by John根据 novel " * 10)
    assert is_degenerate_mmvet_output(b1_collapse) is True
    assert is_degenerate_mmvet_output(b4_loop) is True
    assert is_degenerate_mmvet_output(v1_172_loop) is True
    assert score_mmvet_answer(b1_collapse, "sample A") == 0.0
    assert score_mmvet_answer(b4_loop, "sample A") == 0.0
    assert score_mmvet_answer(v1_172_loop, "Schindler's List") == 0.0

    # Valid non-degenerate answers must NOT be rejected
    assert is_degenerate_mmvet_output("The answer is 0.") is False
    assert is_degenerate_mmvet_output("1000000000") is False
    assert is_degenerate_mmvet_output("Yes, the apple is labeled organic.") is False
    assert score_mmvet_lexical_proxy("The answer is 0.", "0") == 1.0


def test_mmvet_normal_and_or_rubric_cases() -> None:
    """Standard `<AND>` / `<OR>` / `<think>` rubric cases remain accurate in `[0.0, 1.0]`."""
    assert score_mmvet_lexical_proxy("The sky is clearly blue and bright.", "blue<AND>bright") == 1.0
    assert score_mmvet_lexical_proxy("The sky is blue.", "blue<AND>bright") == 0.5
    assert score_mmvet_lexical_proxy("Nothing matches here.", "blue<AND>bright") == 0.0
    assert score_mmvet_lexical_proxy("The fruit is an orange.", "orange<OR>tangerine") == 1.0
    assert score_mmvet_lexical_proxy("The fruit is a tangerine.", "orange<OR>tangerine") == 1.0
    assert score_mmvet_lexical_proxy("The solutions are -1 and -5.", "-1<AND>-5") == 1.0
    assert score_mmvet_lexical_proxy("The only solution is -1.", "-1<AND>-5") == 0.5
    assert score_mmvet_lexical_proxy("<think>Maybe blue? No, red.</think>\nRed", "red") == 1.0
    assert score_mmvet_lexical_proxy("<think>Maybe blue? No, red.</think>\nRed", "blue") == 0.0
    assert score_mmvet_lexical_proxy("<think>calc</think> About 45%.", "45 percent") == 1.0


# ==================== 2. `LocalLLMJudge` Prompt Builder, Parser & Offline Stub ====================


def test_local_llm_judge_prompt_builder() -> None:
    prompt = build_mmvet_judge_prompt(
        question="What is the result of the second equation?\nShow value.",
        ground_truth="7<OR>=7",
        prediction="<think>7 + 2 = 9</think>\nThe answer | is 9.",
    )
    assert "<AND>" in prompt and "<OR>" in prompt
    assert "Score: 0.0" in prompt and "Score: 0.5" in prompt and "Score: 1.0" in prompt
    assert "Question: What is the result of the second equation? Show value." in prompt
    assert "Ground Truth: 7<OR>=7" in prompt
    assert "Prediction: The answer / is 9." in prompt
    assert "<think>" not in prompt.split("Prediction:", 1)[1]
    assert prompt.splitlines()[-1] == "Score:"


@pytest.mark.parametrize(
    ("raw_output", "expected_score", "expected_ok"),
    [
        ("0.0", 0.0, True),
        ("0.5", 0.5, True),
        ("1.0", 1.0, True),
        ("0", 0.0, True),
        ("1", 1.0, True),
        ("Score: 0.8", 0.8, True),
        ("Score: **0.7**", 0.7, True),
        ("Correctness score is 0.6.", 0.6, True),
        ("0.9 / 1.0", 0.9, True),
        ("<|im_start|><think>half right</think>\n0.5<|im_end|>", 0.5, True),
        ("", None, False),
        ("Unable to evaluate this answer.", None, False),
        ("Score: 5.0", None, False),
        ("Score: -0.2", None, False),
        ("1.5", None, False),
        ("7 + 2 = 9", None, False),
    ],
)
def test_parse_mmvet_judge_score_formats_and_malformed(
    raw_output: str, expected_score: float | None, expected_ok: bool
) -> None:
    score, ok = parse_mmvet_judge_score(raw_output)
    assert ok is expected_ok
    assert score == expected_score


def test_local_llm_judge_offline_stub_caching_and_malformed_fallback() -> None:
    calls: list[str] = []
    scripted = ["0.0", "Score: 0.8", "completely malformed gibberish"]

    def _stub_generate(prompt: str) -> str:
        calls.append(prompt)
        return scripted[len(calls) - 1]

    judge = LocalLLMJudge(generate_fn=_stub_generate, judge_model_id="stub/qwen2.5-7b-test", fallback_to_lexical=True)
    assert judge.available is True
    assert judge.scorer_type == MMVET_SCORER_LLM_JUDGE_LOCAL
    assert judge.judge_model_id == "stub/qwen2.5-7b-test"

    # 1. Valid 0.0 parse + cache hit on repeated call
    r1 = judge.score("What is 7+2?", "7", "7+2 is 9")
    assert r1["score"] == 0.0
    assert r1["scorer_type"] == MMVET_SCORER_LLM_JUDGE_LOCAL
    assert r1["judge_model_id"] == "stub/qwen2.5-7b-test"
    assert r1["parse_ok"] is True
    assert r1["fallback_used"] is False
    assert r1["raw_judge_output"] == "0.0"
    assert r1["lexical_proxy_score"] == 0.0

    r1_cached = score_mmvet_with_llm_judge("What is 7+2?", "7", "7+2 is 9", judge=judge)
    assert r1_cached == r1
    assert len(calls) == 1  # Memoized cache hit

    # 2. Valid "Score: 0.8" parse
    r2 = judge.score("Explain scene", "cat<AND>dog", "A cat and a puppy")
    assert r2["score"] == 0.8
    assert r2["parse_ok"] is True
    assert r2["fallback_used"] is False
    assert r2["raw_judge_output"] == "Score: 0.8"

    # 3. Malformed judge output falls back transparently to hardened lexical proxy
    r3 = judge.score("What color?", "red", "The car is red.")
    assert r3["parse_ok"] is False
    assert r3["fallback_used"] is True
    assert r3["fallback_reason"] == "malformed_judge_output"
    assert r3["raw_judge_output"] == "completely malformed gibberish"
    assert r3["score"] == 1.0  # Lexical proxy fallback for "red" in "The car is red."
    assert len(calls) == 3

    # 4. Malformed fallback with fallback_to_lexical=False yields 0.0 with parse_ok=False
    r4 = score_mmvet_with_llm_judge(
        "What color?",
        "red",
        "The car is red.",
        generate_fn=lambda _p: "not a score",
        judge_model_id="stub/strict",
        fallback_to_lexical=False,
    )
    assert r4["parse_ok"] is False
    assert r4["fallback_used"] is True
    assert r4["score"] == 0.0
    assert r4["lexical_proxy_score"] == 1.0


def test_exactness_evaluator_attaches_optional_local_llm_judge() -> None:
    judge = LocalLLMJudge(generate_fn=lambda _p: "1.0", judge_model_id="stub/eval-judge")
    ev = ExactnessEvaluator(mmvet_judge=judge)
    sessions = [
        InterleavedSession(
            session_id="s0",
            quadrant="multi_image_vqa",
            source_dataset="mmvet",
            turns=[InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt="What color?", expected_answer="red")],
        )
    ]
    out = [{"session_id": "s0", "status": "ok", "ar_texts": ["Red"], "image_paths_out": []}]
    rep = ev.evaluate_parity_and_quality(sessions, out, out, strict_ssim_1=True)
    assert rep["mmvet_scorer_type"] == MMVET_SCORER_LEXICAL_PROXY
    assert rep["mmvet_ref_score_pct"] == 100.0
    assert rep["mmvet_llm_judge_enabled"] is True
    assert rep["mmvet_llm_judge_model_id"] == "stub/eval-judge"
    assert rep["mmvet_llm_judge_ref_score_pct"] == 100.0
    assert rep["mmvet_llm_judge_delta_pct"] == 0.0
    assert len(rep["mmvet_llm_judge_records"]) == 1


# ==================== 3. Module 4 CLI Options, Full 218-Question Selection & BI Report Payload ====================


def test_module4_cli_defaults_backward_compat_and_218_selection() -> None:
    parser = build_arg_parser()

    # Default run: --mmvet-max-questions=0 (ALL 218/218), --mmvet-scorer="both", --include-batch-invariant=False
    args_def = parser.parse_args(["--model-dir", "/m", "--output-dir", "/o"])
    assert args_def.mmvet_max_questions == 0
    assert args_def.mmvet_items is None
    assert args_def.mmvet_scorer == "both"
    assert args_def.include_batch_invariant is False
    assert args_def.mmvet_only is False
    assert _resolve_mmvet_question_limit(args_def.mmvet_max_questions, args_def.mmvet_items) == 0

    # Stage-1 Gate backward-compatible `--mmvet-items 48`
    args_gate = parser.parse_args(["--model-dir", "/m", "--output-dir", "/o", "--mmvet-items", "48"])
    assert _resolve_mmvet_question_limit(args_gate.mmvet_max_questions, args_gate.mmvet_items) == 48

    # Full unified Table-2 run flags
    args_full = parser.parse_args([
        "--model-dir", "/m",
        "--output-dir", "/o",
        "--bench-dir", "/b",
        "--mmvet-max-questions", "0",
        "--mmvet-scorer", "both",
        "--include-batch-invariant",
        "--judge-model-dir", "/shared/data/MORPHSERVE/models/InternVL-U",
        "--mmvet-only",
    ])
    assert args_full.mmvet_max_questions == 0
    assert args_full.mmvet_scorer == "both"
    assert args_full.include_batch_invariant is True
    assert args_full.judge_model_dir == Path("/shared/data/MORPHSERVE/models/InternVL-U")
    assert args_full.mmvet_only is True

    # Full 218/218 selection MUST NOT truncate to 216 (multiple of 4)!
    all_218 = [{"question_id": f"v1_{i}", "question": f"Q{i}", "answer": "7"} for i in range(218)]
    assert len(_select_mmvet_subset(all_218, 0)) == 218
    assert len(_select_mmvet_subset(all_218, 48)) == 48
    assert len({x["question_id"] for x in _select_mmvet_subset(all_218, 48)}) == 48


def test_module4_mmvet_report_payload_two_tier_and_batch_invariant() -> None:
    items = [
        {"question_id": "v1_4", "capability": "ocr,math", "question": "Result?", "answer": "7<OR>=7"},
        {"question_id": "v1_100", "capability": "ocr,know", "question": "Which sample?", "answer": "sample A"},
        {"question_id": "v1_24", "capability": "rec,spat", "question": "Which fruit?", "answer": "orange"},
        {"question_id": "v1_0", "capability": "ocr,math", "question": "Solve x", "answer": "-1<AND>-5"},
    ]
    b1_texts = ["7+2 is 9", "00000000000000000000", "The fruit is orange.", "x = -1 and x = -5."]
    b4_texts = ["7+2 is 9", "00000000000000000000", "The fruit is apple.", "x = -1 and x = -5."]
    bi_b1_texts = list(b1_texts)
    bi_b4_texts = list(b1_texts)  # 100% batch-invariant match with BI B=1
    toks_b1 = [[1, 2, 3], [4, 4, 4], [5, 6], [7, 8, 9]]
    toks_b4 = [[1, 2, 3], [4, 4, 4], [5, 99], [7, 8, 9]]

    def _stub_judge(prompt: str) -> str:
        pred_line = next((ln for ln in reversed(prompt.splitlines()) if ln.startswith("Prediction:")), "")
        if "orange" in pred_line:
            return "1.0"
        if "-1" in pred_line and "-5" in pred_line:
            return "1.0"
        return "0.0"

    judge = LocalLLMJudge(generate_fn=_stub_judge, judge_model_id="stub/bagel-qwen2.5-7b")
    bi_probe: dict[str, Any] = {
        "available": True,
        "batch_sizes_tested": [1, 2, 3, 4],
        "all_b1_to_b4_bit_exact": True,
        "max_logit_diff_vs_cublas": 0.015625,
    }
    payload = _build_mmvet_report_payload(
        items,
        total_available_items=218,
        max_ar_tokens=384,
        mmvet_scorer="both",
        b1_texts=b1_texts,
        b1_tok_ids=toks_b1,
        b4_texts=b4_texts,
        b4_tok_ids=toks_b4,
        judge=judge,
        bi_b1_texts=bi_b1_texts,
        bi_b1_tok_ids=toks_b1,
        bi_b4_texts=bi_b4_texts,
        bi_b4_tok_ids=toks_b1,
        bi_gemm_calls_b1=1120,
        bi_gemm_calls_b4=280,
        bi_self_consistency=bi_probe,
    )

    assert payload["num_items"] == 4
    assert payload["total_available_items"] == 218
    assert payload["scorer_type"] == MMVET_SCORER_LLM_JUDGE_LOCAL
    assert payload["judge_model_id"] == "stub/bagel-qwen2.5-7b"
    # Both v1_4 and v1_100 score 0.0 -> 2/4 = 50.0% for B=1, 1/4 = 25.0% for B=4
    assert payload["lexical_proxy"]["scorer_type"] == MMVET_SCORER_LEXICAL_PROXY
    assert payload["lexical_proxy"]["b1_mmvet_score_pct"] == 50.0
    assert payload["lexical_proxy"]["b4_mmvet_score_pct"] == 25.0
    assert payload["lexical_proxy"]["b1_degenerate_count"] == 1
    assert payload["llm_judge"]["scorer_type"] == MMVET_SCORER_LLM_JUDGE_LOCAL
    assert payload["llm_judge"]["b1_mmvet_score_pct"] == 50.0
    assert payload["llm_judge"]["b4_mmvet_score_pct"] == 25.0
    assert payload["llm_judge"]["b1_parse_ok_pct"] == 100.0
    # Batch-invariant arm: 100% agreement between BI B=1 and BI B=4, 0.0% delta!
    bi = payload["batch_invariant"]
    assert bi["bi_b4_vs_b1_exact_text_match_pct"] == 100.0
    assert bi["bi_b4_vs_b1_exact_token_seq_match_pct"] == 100.0
    assert bi["bi_b4_vs_b1_mean_token_match_pct"] == 100.0
    assert bi["lexical_proxy"]["bi_b4_vs_b1_delta_pct"] == 0.0
    assert bi["llm_judge"]["bi_b4_vs_b1_delta_pct"] == 0.0
    assert bi["self_consistency_b1_to_b4"]["max_logit_diff_vs_cublas"] == 0.015625
    # Per-item audit fields present
    assert payload["items"][0]["id"] == "v1_4"
    assert payload["items"][0]["b1_lexical_score"] == 0.0
    assert payload["items"][0]["b1_llm_judge_score"] == 0.0
    assert payload["items"][0]["b1_llm_judge_raw"] == "0.0"
    assert payload["items"][1]["id"] == "v1_100"
    assert payload["items"][1]["b1_degenerate"] is True
