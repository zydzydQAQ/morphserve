"""Interleaved-Bench v2: 4 orthogonal multi-turn multimodal quadrants & BurstGPT/GenTD26 dual-trace scheduler."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

from morphserve.bench.harness import resolve_sources_dir, write_json_report
from morphserve.engine.workload import (
    InterleavedSession,
    InterleavedTurn,
    WorkloadSuite,
    assign_dual_trace_arrivals,
    build_time_window_suite,
    hamilton_apportion,
    scale_arrivals_to_qps,
)

MMVET_PARQUET_URL = "https://hf-mirror.com/datasets/lmms-lab/MMVet/resolve/main/data/test-00000-of-00001.parquet"
MAGICBRUSH_DEV0_URL = (
    "https://hf-mirror.com/datasets/osunlp/MagicBrush/resolve/main/data/dev-00000-of-00004-f147d414270a90e1.parquet"
)
V2_QUADRANTS = ("interleaved_co_creation", "multiturn_edit", "multi_image_vqa", "visual_cot_highres")
POST_DIT_INSPECT_PROMPT = (
    "Inspect the generated image carefully: verify object placement, lighting, and suggest one concrete refinement."
)
REFINEMENT_TEMPLATES = (
    "Add soft natural warm lighting while preserving the main subject and object placement.",
    "Enhance background depth and subtle realistic reflections without altering the foreground composition.",
    "Adjust the scene illumination toward golden hour while keeping fine textures sharp.",
    "Refine color harmony and subtle shadows to make the edited elements blend seamlessly.",
    "Increase foreground detail clarity and balance ambient contrast across the entire frame.",
)
_ACC_FALLBACK_REFINEMENTS = (
    "Add soft natural warm lighting while preserving the edited objects.",
    "Enhance background depth and subtle realistic reflections.",
    "Adjust the lighting to golden hour while keeping the subject intact.",
    "Refine surface textures and balance overall scene contrast cleanly.",
)


def _normalize_interarrivals(deltas: list[float]) -> list[float]:
    positive = [max(0.0, float(d)) for d in deltas]
    if not positive or sum(positive) <= 0.0:
        return [1.0] * max(1, len(positive))
    mean_d = sum(positive) / float(len(positive))
    return [d / mean_d for d in positive]


def load_burstgpt_interarrivals(csv_path: Path, max_events: int = 2000) -> list[float]:
    """Parse normalized inter-arrival deltas (mean=1.0) from BurstGPT CSV."""
    ts: list[float] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if (raw := row.get("Timestamp")) is None:
                continue
            try:
                ts.append(float(raw))
            except ValueError:
                continue
            if len(ts) >= max_events + 1:
                break
    return _normalize_interarrivals([max(0.0, ts[i] - ts[i - 1]) for i in range(1, len(ts))]) if len(ts) >= 2 else [1.0]


def load_burstgpt_response_lengths(csv_path: Path, max_events: int = 200000) -> list[int]:
    """Parse positive `Response tokens` counts from BurstGPT CSV for bounded AR decode-length sampling."""
    lengths: list[int] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if (raw := row.get("Response tokens")) is None:
                continue
            try:
                tok = int(float(raw))
            except ValueError:
                continue
            if tok > 0:
                lengths.append(tok)
                if len(lengths) >= max_events:
                    break
    return lengths


def _sample_bounded_ar_length(rng: random.Random, pool: list[int], lo: int, hi: int, fallback_mode: int) -> int:
    val = int(pool[rng.randrange(len(pool))]) if pool else int(round(rng.triangular(lo, hi, fallback_mode)))
    return max(lo, min(hi, val))


def load_gentd26_interarrivals(csv_path: Path, max_events: int = 2000) -> list[float]:
    """Parse normalized inter-arrival deltas (mean=1.0) from GenTD26 successful request trace."""
    ts: list[float] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("predict_status") not in (None, "", "SUCCEED") or not (raw := row.get("gmt_create")):
                continue
            try:
                ts.append(datetime.strptime(raw.strip(), "%Y-%m-%d %H:%M:%S").timestamp())
            except ValueError:
                continue
            if len(ts) >= max_events + 1:
                break
    return _normalize_interarrivals([max(0.0, ts[i] - ts[i - 1]) for i in range(1, len(ts))]) if len(ts) >= 2 else [1.0]


def _ensure_pyarrow(tmp_dir: Path) -> Any:
    try:
        import pyarrow.parquet as pq  # type: ignore

        return pq
    except ImportError:
        pydeps = tmp_dir / "pydeps"
        pydeps.mkdir(parents=True, exist_ok=True)
        if str(pydeps) not in sys.path:
            sys.path.insert(0, str(pydeps))
        try:
            import pyarrow.parquet as pq  # type: ignore

            return pq
        except ImportError:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", str(pydeps),
                 "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "pyarrow"],
                check=True,
            )
            import pyarrow.parquet as pq  # type: ignore

            return pq


def _download_if_missing(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "MorphServe-BenchBuilder/2.0"})
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)
    tmp.replace(dst)
    return dst


def _save_png_capped(raw_cell: Any, dst_path: Path, max_edge: int = 1024) -> bool:
    from PIL import Image

    b = raw_cell.get("bytes") if isinstance(raw_cell, dict) else raw_cell
    if not isinstance(b, (bytes, bytearray, memoryview)) or not b:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(bytes(b))) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_edge:
            sc = max_edge / float(max(w, h))
            rgb = rgb.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.BICUBIC)
        rgb.save(dst_path, format="PNG")
    return True


def _extract_mmvet(pq: Any, parquet_path: Path, out_dir: Path) -> list[dict[str, Any]]:
    (out_dir / "images/mmvet").mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    idx = 0
    with parquet_path.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        cols = [c for c in ("question_id", "image", "question", "answer", "capability") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=8, columns=cols):
            for row in batch.to_pylist():
                rel = f"images/mmvet/{idx:04d}.png"
                qid = str(row.get("question_id") or f"mmvet_{idx:04d}")
                idx += 1
                if _save_png_capped(row.get("image"), out_dir / rel, max_edge=1024):
                    items.append({
                        "question_id": qid, "image_path": rel, "question": str(row.get("question") or "").strip(),
                        "answer": str(row.get("answer") or "").strip(), "capability": str(row.get("capability") or "").strip(),
                    })
    write_json_report(out_dir / "mmvet_questions.json", items)  # type: ignore[arg-type]
    return items


def _extract_magicbrush(pq: Any, parquet_path: Path, out_dir: Path, max_sessions: int = 45) -> list[dict[str, Any]]:
    (out_dir / "images/magicbrush").mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    src_bytes: dict[str, bytes] = {}
    with parquet_path.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        cols = [c for c in ("img_id", "turn_index", "source_img", "instruction") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=8, columns=cols):
            for row in batch.to_pylist():
                if not (img_id := str(row.get("img_id") or "")):
                    continue
                t_idx = int(row.get("turn_index") or 1)
                if img_id not in src_bytes:
                    sc = row.get("source_img")
                    b = sc.get("bytes") if isinstance(sc, dict) else sc
                    if isinstance(b, (bytes, bytearray, memoryview)):
                        src_bytes[img_id] = bytes(b)
                grouped.setdefault(img_id, []).append({"turn_index": t_idx, "instruction": str(row.get("instruction") or "").strip()})
            if len(grouped) >= max_sessions * 3:
                break

    sessions: list[dict[str, Any]] = []
    for img_id in sorted(grouped, key=lambda k: (-len(grouped[k]), k)):
        rel_src = f"images/magicbrush/{img_id}_src.png"
        if not _save_png_capped(src_bytes.get(img_id), out_dir / rel_src, max_edge=1024):
            continue
        turns = [{"turn_index": int(r["turn_index"]), "instruction": r["instruction"]}
                 for r in sorted(grouped[img_id], key=lambda x: int(x["turn_index"])) if r["instruction"]]
        if turns:
            sessions.append({"img_id": img_id, "source_image": rel_src, "turns": turns})
            if len(sessions) >= max_sessions:
                break
    write_json_report(out_dir / "magicbrush_sessions.json", sessions)  # type: ignore[arg-type]
    return sessions


def _copy_mse_and_load(sources_dir: Path, out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mse_src, mse_dst = sources_dir / "mse-bench/images", out_dir / "images/mse-bench"
    if mse_src.is_dir() and mse_src.resolve() != mse_dst.resolve():
        if mse_dst.exists():
            shutil.rmtree(mse_dst)
        shutil.copytree(mse_src, mse_dst)
    templates = list(json.loads((sources_dir / "mse_editing_sessions.json").read_text(encoding="utf-8")).get("templates", []))
    geneval_items = [
        {**json.loads(line), "index": idx}
        for idx, line in enumerate((sources_dir / "geneval_evaluation_metadata.jsonl").read_text(encoding="utf-8").splitlines())
        if line.strip()
    ]
    return templates, geneval_items


def _round_robin_by_tag(items: list[dict[str, Any]], limit: int, *, seed_list: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    out = list(seed_list or [])
    seen = {str(m.get("prompt", "")) for m in out}
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for obj in items:
        if str(obj.get("prompt", "")) not in seen:
            by_tag.setdefault(str(obj.get("tag", "other")), []).append(obj)
    tags = sorted(by_tag)
    idx = 0
    while len(out) < limit and tags:
        added = False
        for tag in tags:
            if idx < len(by_tag[tag]) and len(out) < limit:
                out.append(by_tag[tag][idx])
                added = True
        if not added:
            break
        idx += 1
    return out[:limit]


def _make_edit4_turns(src_img: str, prompts: list[str], hw: int) -> list[InterleavedTurn]:
    return [
        InterleavedTurn(
            turn_idx=ti, modality_plan="dit_edit", prompt=p_txt,
            image_paths=[src_img] if ti == 0 else [], height=hw, width=hw, dit_steps=20, use_prev_image=(ti > 0),
        )
        for ti, p_txt in enumerate(prompts[:4])
    ]


def _make_vqa_turn_prompt(ti: int, question: str) -> str:
    if ti == 0:
        return question
    return f"Now inspect the second image as well: {question}" if ti == 1 else f"Finally, inspect the third image and answer: {question}"


def _build_quadrant_pools(
    mmvet_items: list[dict[str, Any]],
    magicbrush_items: list[dict[str, Any]],
    mse_templates: list[dict[str, Any]],
    geneval_items: list[dict[str, Any]],
    seed: int = 2026,
    burstgpt_response_lengths: list[int] | None = None,
) -> dict[str, list[InterleavedSession]]:
    """Build Interleaved-Bench v2 pools across 4 clean orthogonal multi-turn quadrants."""
    rng, len_rng = random.Random(seed), random.Random(seed + 101)
    gv_shuffled = list(geneval_items)
    rng.shuffle(gv_shuffled)

    raw_resp = [int(v) for v in (burstgpt_response_lengths or ()) if int(v) > 0]
    ar_pool = [v for v in raw_resp if 64 <= v <= 192] or [max(64, min(192, v)) for v in raw_resp]
    cot_pool = [v for v in raw_resp if 96 <= v <= 160] or [max(96, min(160, v)) for v in raw_resp]

    # Q1: `interleaved_co_creation`
    co_creation_pool: list[InterleavedSession] = []
    for i in range(60):
        hw = 1024 if (((i // 4) + i) % 4 == 3) else 512
        mode, ref_tpl = i % 4, REFINEMENT_TEMPLATES[i % len(REFINEMENT_TEMPLATES)]
        if mode == 0 and mse_templates:
            tpl = mse_templates[(i // 4) % len(mse_templates)]
            raw_turns = tpl.get("turns", [])
            t1_inst = str(raw_turns[0]["prompt"]) if raw_turns else ref_tpl
            t3_inst = str(raw_turns[1]["prompt"]) if len(raw_turns) > 1 else ref_tpl
            t0_prompt = f"Analyze the source image composition, lighting, and primary subjects, and plan a clean visual edit for: {t1_inst}"
            t0_imgs, t1_plan, t1_meta, src = [f"images/mse-bench/{Path(tpl['source_image']['path']).name}"], "dit_edit", {}, "mse-bench"
        elif mode == 1 and magicbrush_items:
            mb = magicbrush_items[(i // 4) % len(magicbrush_items)]
            mb_turns = mb.get("turns", [])
            t1_inst = str(mb_turns[0]["instruction"]) if mb_turns else ref_tpl
            t3_inst = str(mb_turns[1]["instruction"]) if len(mb_turns) > 1 else ref_tpl
            t0_prompt = f"Analyze the source image layout and foreground objects, and plan how to execute this edit cleanly: {t1_inst}"
            t0_imgs, t1_plan, t1_meta, src = [str(mb["source_image"])], "dit_edit", {}, "magicbrush"
        elif mode == 2 and mmvet_items:
            mv = mmvet_items[(i // 4) % len(mmvet_items)]
            t0_prompt = f"Analyze the source image carefully to answer '{mv['question']}' and propose one visual enhancement to clarify the scene."
            t0_imgs = [str(mv["image_path"])] if mv.get("image_path") else []
            t1_plan = "dit_edit" if t0_imgs else "dit_t2i"
            t1_inst, t3_inst, t1_meta, src = REFINEMENT_TEMPLATES[(i + 1) % len(REFINEMENT_TEMPLATES)], REFINEMENT_TEMPLATES[(i + 2) % len(REFINEMENT_TEMPLATES)], {}, "mmvet"
        else:
            gv = gv_shuffled[i % len(gv_shuffled)] if gv_shuffled else {"prompt": "a red apple on a wooden table"}
            t1_inst = str(gv["prompt"])
            t0_prompt = f"Plan the exact object placement, perspective, color harmony, and lighting before synthesizing the target scene: {t1_inst}"
            t0_imgs, t1_plan, t3_inst, t1_meta, src = [], "dit_t2i", ref_tpl, (dict(gv) if "include" in gv else {}), "geneval"

        t0_tok = _sample_bounded_ar_length(len_rng, ar_pool, 64, 192, 110)
        t2_tok = _sample_bounded_ar_length(len_rng, ar_pool, 64, 192, 110)
        co_creation_pool.append(InterleavedSession(
            session_id=f"cocreate_{i:03d}", quadrant="interleaved_co_creation", source_dataset=src,
            turns=[
                InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt=t0_prompt, image_paths=t0_imgs, max_ar_tokens=t0_tok, use_prev_image=False),
                InterleavedTurn(turn_idx=1, modality_plan=t1_plan, prompt=t1_inst, image_paths=[], height=hw, width=hw, dit_steps=20, geneval_meta=t1_meta, use_prev_image=False),
                InterleavedTurn(turn_idx=2, modality_plan="ar_only", prompt=POST_DIT_INSPECT_PROMPT, image_paths=[], max_ar_tokens=t2_tok, use_prev_image=True),
                InterleavedTurn(turn_idx=3, modality_plan="dit_edit", prompt=t3_inst, image_paths=[], height=hw, width=hw, dit_steps=20, use_prev_image=True),
            ],
        ))

    # Q2: `multiturn_edit`
    edit_pool: list[InterleavedSession] = []
    for i, mb in enumerate(magicbrush_items):
        insts = [str(t["instruction"]).strip() for t in mb.get("turns", []) if str(t.get("instruction", "")).strip()]
        while len(insts) < 4:
            insts.append(REFINEMENT_TEMPLATES[(i + len(insts)) % len(REFINEMENT_TEMPLATES)])
        edit_pool.append(InterleavedSession(
            session_id=f"edit_mb_{i:03d}", quadrant="multiturn_edit", source_dataset="magicbrush",
            turns=_make_edit4_turns(str(mb["source_image"]), insts, 1024 if (i % 4 == 3) else 512),
        ))
    for i, tpl in enumerate(mse_templates[:45]):
        prompts = [str(t["prompt"]).strip() for t in tpl.get("turns", []) if str(t.get("prompt", "")).strip()]
        while len(prompts) < 4:
            prompts.append(REFINEMENT_TEMPLATES[(i + len(prompts)) % len(REFINEMENT_TEMPLATES)])
        edit_pool.append(InterleavedSession(
            session_id=f"edit_mse_{i:03d}", quadrant="multiturn_edit", source_dataset="mse-bench",
            turns=_make_edit4_turns(f"images/mse-bench/{Path(tpl['source_image']['path']).name}", prompts, 1024 if (i % 4 == 3) else 512),
        ))
    rng.shuffle(edit_pool)

    # Q3: `multi_image_vqa`
    vqa_pool: list[InterleavedSession] = []
    pos = vqa_idx = 0
    while len(mmvet_items) >= 2 and pos + 2 <= len(mmvet_items):
        n_turns = 2 if (vqa_idx % 2 == 0 or pos + 3 > len(mmvet_items)) else 3
        chunk = mmvet_items[pos : pos + n_turns]
        pos += n_turns
        vqa_pool.append(InterleavedSession(
            session_id=f"vqa_{vqa_idx:03d}", quadrant="multi_image_vqa", source_dataset="mmvet",
            turns=[
                InterleavedTurn(
                    turn_idx=ti, modality_plan="ar_only", prompt=_make_vqa_turn_prompt(ti, str(item["question"])),
                    image_paths=[str(item["image_path"])] if item.get("image_path") else [],
                    max_ar_tokens=_sample_bounded_ar_length(len_rng, ar_pool, 64, 192, 110),
                    expected_answer=str(item.get("answer", "")), use_prev_image=False,
                )
                for ti, item in enumerate(chunk)
            ],
        ))
        vqa_idx += 1

    # Q4: `visual_cot_highres`
    vcot_pool: list[InterleavedSession] = []
    for i, gv in enumerate(gv_shuffled[:60]):
        plan = "cot_then_dit" if (i % 2 == 0) else "dit_t2i"
        hw = 1024 if ((i // 2) % 2 == 1) else 512
        cot_tokens = _sample_bounded_ar_length(len_rng, cot_pool, 96, 160, 120) if plan == "cot_then_dit" else 0
        vcot_pool.append(InterleavedSession(
            session_id=f"vcot_hires_{i:03d}", quadrant="visual_cot_highres", source_dataset="geneval",
            turns=[InterleavedTurn(
                turn_idx=0, modality_plan=plan, prompt=str(gv["prompt"]), image_paths=[],
                height=hw, width=hw, dit_steps=20, max_ar_tokens=cot_tokens, geneval_meta=dict(gv), use_prev_image=False,
            )],
        ))

    return {
        "interleaved_co_creation": co_creation_pool, "multiturn_edit": edit_pool,
        "multi_image_vqa": vqa_pool, "visual_cot_highres": vcot_pool,
    }


def compose_weighted_suite(
    name: str,
    pools: dict[str, list[InterleavedSession]],
    counts: dict[str, int],
    burstgpt_deltas: list[float],
    gentd26_deltas: list[float],
    target_qps: float = 0.6,
    seed: int = 2026,
) -> WorkloadSuite:
    rng = random.Random(seed)
    chosen = [
        InterleavedSession(
            session_id=f"{name}_{quad}_{i:03d}", quadrant=src.quadrant, source_dataset=src.source_dataset,
            turns=[InterleavedTurn(**asdict(t)) for t in src.turns], phase_label=src.phase_label,
        )
        for quad, cnt in counts.items()
        for i in range(cnt)
        for src in (pools[quad][i % len(pools[quad])],)
    ]
    rng.shuffle(chosen)
    assign_dual_trace_arrivals(chosen, burstgpt_deltas, gentd26_deltas, target_qps=target_qps)
    span_s = round(max((float(s.arrival_offset_s) for s in chosen), default=0.0), 3)
    return WorkloadSuite(
        name=name, trace_source="burstgpt+gentd26", base_qps=target_qps, sessions=chosen,
        schema="morphserve.interleaved_bench.v2", arrival_duration_s=span_s if span_s > 0.0 else 240.0,
    )


def build_online_phase_shift_suite(
    pools: dict[str, list[InterleavedSession]],
    burstgpt_deltas: list[float],
    gentd26_deltas: list[float],
    *,
    phase_duration_s: float = 120.0,
    target_qps: float = 0.8,
    seed: int = 2026,
) -> WorkloadSuite:
    """Build a single continuous `3 x phase_duration_s` (`360 s`) online modality phase-shift suite."""
    phase_specs = (
        ("ar80_dit20", {"multi_image_vqa": 0.55, "interleaved_co_creation": 0.25, "multiturn_edit": 0.10, "visual_cot_highres": 0.10}),
        ("ar20_dit80", {"multi_image_vqa": 0.10, "interleaved_co_creation": 0.20, "multiturn_edit": 0.40, "visual_cot_highres": 0.30}),
        ("ar50_dit50", {"interleaved_co_creation": 0.30, "multiturn_edit": 0.25, "multi_image_vqa": 0.25, "visual_cot_highres": 0.20}),
    )
    rng = random.Random(seed)
    p_dur, qps = max(1.0, float(phase_duration_s)), max(1e-4, float(target_qps))
    n_per_phase = max(4, int(round(p_dur * qps)))
    target_span = max(0.0, p_dur - min(0.5 * p_dur, 1.0 / qps))
    cursors = {q: 0 for q in pools}
    all_sessions: list[InterleavedSession] = []
    phase_schedule: list[dict[str, Any]] = []
    b_base, g_base = list(burstgpt_deltas or [1.0]), list(gentd26_deltas or [1.0])

    for p_idx, (p_label, weights) in enumerate(phase_specs):
        start_s, end_s = round(p_idx * p_dur, 3), round((p_idx + 1) * p_dur, 3)
        counts = hamilton_apportion(n_per_phase, {q: w for q, w in weights.items() if pools.get(q)})
        phase_sessions: list[InterleavedSession] = []
        for quad, cnt in counts.items():
            pool, cur = pools[quad], cursors.get(quad, 0)
            for j in range(cnt):
                src = pool[(cur + j) % len(pool)]
                phase_sessions.append(InterleavedSession(
                    session_id=f"ps_p{p_idx}_{p_label}_{quad}_{j:03d}", quadrant=src.quadrant,
                    source_dataset=src.source_dataset, turns=[InterleavedTurn(**asdict(t)) for t in src.turns], phase_label=p_label,
                ))
            cursors[quad] = cur + cnt
        rng.shuffle(phase_sessions)
        b_rot, g_rot = (p_idx * 97) % len(b_base), (p_idx * 89) % len(g_base)
        assign_dual_trace_arrivals(
            phase_sessions, b_base[b_rot:] + b_base[:b_rot], g_base[g_rot:] + g_base[:g_rot],
            target_qps=qps, target_span_s=target_span,
        )
        for s in phase_sessions:
            s.arrival_offset_s = round(start_s + float(s.arrival_offset_s), 4)
        phase_sessions.sort(key=lambda s: (s.arrival_offset_s, s.session_id))
        all_sessions.extend(phase_sessions)
        phase_schedule.append({
            "phase_idx": p_idx, "phase_label": p_label, "start_s": start_s, "end_s": end_s,
            "weights": dict(weights), "quadrant_counts": counts, "num_sessions": len(phase_sessions),
        })

    total_s = round(len(phase_specs) * p_dur, 3)
    warmup_s = 20.0 if total_s > 20.0 else 0.0
    return WorkloadSuite(
        name=f"phase_shift_{int(round(total_s))}s", trace_source="burstgpt+gentd26_online_phase_shift",
        base_qps=qps, sessions=all_sessions, schema="morphserve.interleaved_bench.v2",
        warmup_s=warmup_s, steady_s=round(max(0.0, total_s - warmup_s), 3), cooldown_s=0.0,
        arrival_duration_s=total_s, phase_schedule=phase_schedule,
    )


def _load_stratified_geneval_metas(bench_root: Path, limit: int = 64) -> list[dict[str, Any]]:
    base_acc_path = bench_root / "suites/accuracy_geneval_mmvet.json"
    metas: list[dict[str, Any]] = []
    if base_acc_path.is_file():
        for s in WorkloadSuite.load_json(base_acc_path).sessions:
            for t in s.turns:
                if t.geneval_meta:
                    metas.append({"prompt": t.prompt, **dict(t.geneval_meta)})
    if len(metas) >= limit:
        return metas[:limit]
    gv_jsonl = resolve_sources_dir(bench_root) / "geneval_evaluation_metadata.jsonl"
    if gv_jsonl.is_file():
        raw = [
            {**json.loads(line), "index": idx}
            for idx, line in enumerate(gv_jsonl.read_text(encoding="utf-8").splitlines()) if line.strip()
        ]
        return _round_robin_by_tag(raw, limit, seed_list=metas)
    return metas[:limit]


def build_m3_active_accuracy_suite(
    bench_root: Path,
    *,
    num_co_creation: int = 36,
    num_edit_4turn: int = 36,
    num_multiturn_mmvet: int = 36,
    num_cot_geneval: int = 36,
) -> WorkloadSuite:
    """Build the Interleaved-Bench v2 4-quadrant downstream accuracy & parity suite (`144` sessions)."""
    bench_root = Path(bench_root)
    base_acc_path = bench_root / "suites/accuracy_geneval_mmvet.json"
    base_acc = WorkloadSuite.load_json(base_acc_path) if base_acc_path.is_file() else None
    src_dir = resolve_sources_dir(bench_root)
    geneval_metas = _load_stratified_geneval_metas(bench_root, limit=max(64, int(num_cot_geneval) + int(num_co_creation)))

    def _pad4(prompts: list[str], idx: int) -> list[str]:
        out = list(prompts)
        while len(out) < 4:
            out.append(_ACC_FALLBACK_REFINEMENTS[(idx + len(out)) % len(_ACC_FALLBACK_REFINEMENTS)])
        return out[:4]

    mse_items: list[dict[str, Any]] = []
    if (mse_json := src_dir / "mse_editing_sessions.json").is_file():
        for idx, tpl in enumerate(json.loads(mse_json.read_text(encoding="utf-8")).get("templates", [])):
            img_rel = f"images/mse-bench/{Path(tpl['source_image']['path']).name}"
            raw_turns = [str(rt["prompt"]).strip() for rt in tpl.get("turns", []) if str(rt.get("prompt", "")).strip()]
            if (bench_root / img_rel).is_file() and raw_turns:
                mse_items.append({"idx": idx, "source_image": img_rel, "prompts": _pad4(raw_turns, idx)})

    mb_items: list[dict[str, Any]] = []
    if (mb_json := bench_root / "magicbrush_sessions.json").is_file():
        for idx, mb in enumerate(json.loads(mb_json.read_text(encoding="utf-8"))):
            src_rel = str(mb.get("source_image", ""))
            insts = [str(x["instruction"]).strip() for x in mb.get("turns", []) if str(x.get("instruction", "")).strip()]
            if src_rel and (bench_root / src_rel).is_file() and insts:
                mb_items.append({"idx": idx, "source_image": src_rel, "prompts": _pad4(insts, idx)})

    mmvet_pool: list[dict[str, str]] = []
    if (mmvet_json := bench_root / "mmvet_questions.json").is_file():
        mmvet_pool = [it for it in json.loads(mmvet_json.read_text(encoding="utf-8")) if (bench_root / str(it.get("image_path", ""))).is_file()]
    elif base_acc is not None:
        mmvet_pool = [
            {"image_path": s.turns[0].image_paths[0] if s.turns[0].image_paths else "", "question": s.turns[0].prompt, "answer": s.turns[0].expected_answer}
            for s in base_acc.sessions if s.source_dataset == "mmvet" and s.turns
        ]

    sessions: list[InterleavedSession] = []

    # 1. Q1: 4-turn bidirectional `interleaved_co_creation`
    for i in range(int(num_co_creation)):
        ref_txt, slot = _ACC_FALLBACK_REFINEMENTS[i % len(_ACC_FALLBACK_REFINEMENTS)], i % 3
        if slot == 0 and mse_items:
            it = mse_items[(i // 3) % len(mse_items)]
            t0_imgs, t1_plan, t1_p, t3_p, t1_meta, src_ds = [it["source_image"]], "dit_edit", it["prompts"][0], it["prompts"][1], {}, "mse-bench"
            t0_p = f"Analyze the source image composition, lighting, and subjects, and outline a concise visual editing plan for: {t1_p}"
        elif slot == 1 and mb_items:
            it = mb_items[(i // 3) % len(mb_items)]
            t0_imgs, t1_plan, t1_p, t3_p, t1_meta, src_ds = [it["source_image"]], "dit_edit", it["prompts"][0], it["prompts"][1], {}, "magicbrush"
            t0_p = f"Analyze the source image layout and key objects, and plan how to apply this visual edit cleanly: {t1_p}"
        elif geneval_metas:
            gv = geneval_metas[(int(num_cot_geneval) + i) % len(geneval_metas)]
            t0_imgs, t1_plan, t1_p, t3_p, t1_meta, src_ds = [], "dit_t2i", str(gv["prompt"]), ref_txt, dict(gv), "geneval"
            t0_p = f"Plan the exact object placement, colors, spatial composition, and lighting before generating the target image: {t1_p}"
        elif mse_items or mb_items:
            use_mse = bool(mse_items)
            pool_fb = mse_items if use_mse else mb_items
            it = pool_fb[i % len(pool_fb)]
            t0_imgs, t1_plan, t1_p, t3_p, t1_meta, src_ds = [it["source_image"]], "dit_edit", it["prompts"][0], it["prompts"][1], {}, ("mse-bench" if use_mse else "magicbrush")
            t0_p = f"Analyze the source image and plan this edit: {t1_p}"
        else:
            break
        sessions.append(InterleavedSession(
            session_id=f"acc_cocreate_{i:03d}", quadrant="interleaved_co_creation", source_dataset=src_ds, arrival_offset_s=0.0,
            turns=[
                InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt=t0_p, image_paths=t0_imgs, max_ar_tokens=48, use_prev_image=False),
                InterleavedTurn(turn_idx=1, modality_plan=t1_plan, prompt=t1_p, image_paths=[], height=512, width=512, dit_steps=20, geneval_meta=t1_meta, use_prev_image=False),
                InterleavedTurn(turn_idx=2, modality_plan="ar_only", prompt=POST_DIT_INSPECT_PROMPT, image_paths=[], max_ar_tokens=48, use_prev_image=True),
                InterleavedTurn(turn_idx=3, modality_plan="dit_edit", prompt=t3_p, image_paths=[], height=512, width=512, dit_steps=20, use_prev_image=True),
            ],
        ))

    # 2. Q2: 4-turn chained editing (MagicBrush + MSE-Bench interleaved)
    mb_cands = [
        InterleavedSession(session_id=f"acc_edit4_mb_{it['idx']:03d}", quadrant="multiturn_edit", source_dataset="magicbrush", arrival_offset_s=0.0, turns=_make_edit4_turns(it["source_image"], it["prompts"], 512))
        for it in mb_items
    ]
    mse_cands = [
        InterleavedSession(session_id=f"acc_edit4_mse_{it['idx']:03d}", quadrant="multiturn_edit", source_dataset="mse-bench", arrival_offset_s=0.0, turns=_make_edit4_turns(it["source_image"], it["prompts"], 512))
        for it in mse_items
    ]
    edits: list[InterleavedSession] = []
    for i in range(max(len(mb_cands), len(mse_cands))):
        for cand_list in (mb_cands, mse_cands):
            if i < len(cand_list) and len(edits) < int(num_edit_4turn):
                edits.append(cand_list[i])
    sessions.extend(edits[: int(num_edit_4turn)])

    # 3. Q3: multi-turn MMVet VQA
    for i in range(min(int(num_multiturn_mmvet), len(mmvet_pool))):
        n_turns = 2 if (i % 2 == 0) else 3
        sessions.append(InterleavedSession(
            session_id=f"acc_mmvet_mt_{i:03d}", quadrant="multi_image_vqa", source_dataset="mmvet", arrival_offset_s=0.0,
            turns=[
                InterleavedTurn(
                    turn_idx=ti, modality_plan="ar_only", prompt=_make_vqa_turn_prompt(ti, str(it["question"])),
                    image_paths=[str(it["image_path"])] if it.get("image_path") else [],
                    max_ar_tokens=384, expected_answer=str(it.get("answer", "")), use_prev_image=False,
                )
                for ti in range(n_turns)
                for it in (mmvet_pool[(i * 2 + ti) % len(mmvet_pool)],)
            ],
        ))

    # 4. Q4: `visual_cot_highres` GenEval
    for i in range(min(int(num_cot_geneval), len(geneval_metas))):
        gv = geneval_metas[i]
        gv_p = str(gv["prompt"])
        sessions.append(InterleavedSession(
            session_id=f"acc_cot_geneval_{i:03d}", quadrant="visual_cot_highres", source_dataset="geneval", arrival_offset_s=0.0,
            turns=[
                InterleavedTurn(
                    turn_idx=0, modality_plan="ar_only",
                    prompt=f"Think step by step to plan the exact object counts, colors, spatial positions, and clean background layout before generating the image: {gv_p}",
                    max_ar_tokens=48, use_prev_image=False,
                ),
                InterleavedTurn(turn_idx=1, modality_plan="dit_t2i", prompt=gv_p, height=512, width=512, dit_steps=20, geneval_meta=dict(gv), use_prev_image=False),
            ],
        ))

    return WorkloadSuite(
        name="accuracy_v2_4quad_suite", trace_source="deterministic_eval", base_qps=0.8, sessions=sessions,
        schema="morphserve.interleaved_bench.v2", warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=0.0,
    )


def build_interleaved_bench(sources_dir: Path, output_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    mmvet_json, mb_json = output_dir / "mmvet_questions.json", output_dir / "magicbrush_sessions.json"
    if mmvet_json.is_file() and mb_json.is_file() and (output_dir / "images/mmvet").is_dir() and (output_dir / "images/magicbrush").is_dir():
        mmvet_items, mb_items = json.loads(mmvet_json.read_text(encoding="utf-8")), json.loads(mb_json.read_text(encoding="utf-8"))
    else:
        pq = _ensure_pyarrow(tmp_dir)
        mmvet_items = _extract_mmvet(pq, _download_if_missing(MMVET_PARQUET_URL, tmp_dir / "mmvet_test.parquet"), output_dir)
        mb_items = _extract_magicbrush(pq, _download_if_missing(MAGICBRUSH_DEV0_URL, tmp_dir / "magicbrush_dev0.parquet"), output_dir, max_sessions=45)

    mse_templates, geneval_items = _copy_mse_and_load(sources_dir, output_dir)
    burstgpt_csv = sources_dir / "burstgpt_1_sample.csv"
    burstgpt_deltas = load_burstgpt_interarrivals(burstgpt_csv, max_events=2000)
    burstgpt_resp_lens = load_burstgpt_response_lengths(burstgpt_csv)
    gentd26_deltas = load_gentd26_interarrivals(sources_dir / "gentd26_lora_request_trace.csv", max_events=2000)

    pools = _build_quadrant_pools(mmvet_items, mb_items, mse_templates, geneval_items, seed=2026, burstgpt_response_lengths=burstgpt_resp_lens)
    suites_dir = output_dir / "suites"
    suites_dir.mkdir(parents=True, exist_ok=True)

    main_mix = compose_weighted_suite(
        "main_mix_v2_80", pools,
        {"interleaved_co_creation": 24, "multiturn_edit": 20, "multi_image_vqa": 20, "visual_cot_highres": 16},
        burstgpt_deltas, gentd26_deltas, target_qps=0.6, seed=2026,
    )
    main_mix.save_json(suites_dir / "main_mix_v2_80.json")
    main_mix.save_json(suites_dir / "main_mix_80.json")

    for sname, counts in (
        ("skew_ar80_dit20", {"multi_image_vqa": 33, "interleaved_co_creation": 15, "multiturn_edit": 6, "visual_cot_highres": 6}),
        ("skew_ar50_dit50", {"interleaved_co_creation": 18, "multiturn_edit": 15, "multi_image_vqa": 15, "visual_cot_highres": 12}),
        ("skew_ar20_dit80", {"multi_image_vqa": 6, "interleaved_co_creation": 12, "multiturn_edit": 24, "visual_cot_highres": 18}),
    ):
        compose_weighted_suite(sname, pools, counts, burstgpt_deltas, gentd26_deltas, target_qps=0.6, seed=2026).save_json(suites_dir / f"{sname}.json")

    phase_shift_suite = build_online_phase_shift_suite(pools, burstgpt_deltas, gentd26_deltas, phase_duration_s=120.0, target_qps=0.8, seed=2026)
    phase_shift_suite.save_json(suites_dir / "phase_shift_360s.json")

    smoke = compose_weighted_suite(
        "smoke_8gpu_12", pools,
        {"interleaved_co_creation": 3, "multiturn_edit": 3, "multi_image_vqa": 3, "visual_cot_highres": 3},
        burstgpt_deltas, gentd26_deltas, target_qps=0.8, seed=2027,
    )
    for s in smoke.sessions:
        if s.quadrant in ("multiturn_edit", "multi_image_vqa"):
            s.turns = s.turns[:2]
        for t in s.turns:
            if t.modality_plan != "ar_only":
                t.dit_steps = 8
            t.max_ar_tokens = min(t.max_ar_tokens, 24)
    if dit_turns := [t for s in smoke.sessions for t in s.turns if t.modality_plan != "ar_only"]:
        dit_turns[-1].height = dit_turns[-1].width = 1024
        dit_turns[0].height = dit_turns[0].width = 512
    smoke.save_json(suites_dir / "smoke_8gpu_12.json")

    acc_sessions = [
        InterleavedSession(
            session_id=f"acc_geneval_{i:03d}", quadrant="visual_cot_highres", source_dataset="geneval", arrival_offset_s=0.0,
            turns=[InterleavedTurn(turn_idx=0, modality_plan="dit_t2i", prompt=gv["prompt"], height=512, width=512, dit_steps=20, geneval_meta=gv, use_prev_image=False)],
        )
        for i, gv in enumerate(_round_robin_by_tag(geneval_items, 48))
    ] + [
        InterleavedSession(
            session_id=f"acc_mmvet_{i:03d}", quadrant="multi_image_vqa", source_dataset="mmvet", arrival_offset_s=0.0,
            turns=[InterleavedTurn(turn_idx=0, modality_plan="ar_only", prompt=mv["question"], image_paths=[mv["image_path"]], max_ar_tokens=384, expected_answer=mv["answer"], use_prev_image=False)],
        )
        for i, mv in enumerate(mmvet_items[:48])
    ]
    WorkloadSuite(
        name="accuracy_geneval_mmvet", trace_source="deterministic_eval", base_qps=1.0, sessions=acc_sessions,
        schema="morphserve.interleaved_bench.v2", warmup_s=0.0, steady_s=0.0, cooldown_s=0.0, arrival_duration_s=0.0,
    ).save_json(suites_dir / "accuracy_geneval_mmvet.json")

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    total_mib = round(total_bytes / (1024**2), 2)
    if total_mib >= 1024.0:
        raise RuntimeError(f"Interleaved-Bench exceeded <1 GiB budget: {total_mib} MiB")
    manifest = {
        "schema": "morphserve.interleaved_bench.manifest.v2", "total_bytes": total_bytes, "total_mib": total_mib,
        "quadrants": list(V2_QUADRANTS),
        "counts": {
            "mmvet_items": len(mmvet_items), "magicbrush_sessions": len(mb_items), "mse_templates": len(mse_templates),
            "geneval_prompts": len(geneval_items), "burstgpt_deltas": len(burstgpt_deltas),
            "gentd26_deltas": len(gentd26_deltas), "phase_shift_360s_sessions": len(phase_shift_suite.sessions),
        },
        "suites": sorted(p.name for p in suites_dir.glob("*.json")), "status": "ok",
    }
    write_json_report(output_dir / "BENCH_MANIFEST.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build MorphServe Interleaved-Bench v2 dataset & traces")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Unpack parquets & compose v2 suites (<1 GiB)")
    b.add_argument("--sources-dir", type=Path, required=True)
    b.add_argument("--output-dir", type=Path, required=True)
    b.add_argument("--tmp-dir", type=Path, default=Path("/tmp/interleaved_bench_build"))
    args = parser.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build_interleaved_bench(args.sources_dir, args.output_dir, args.tmp_dir), indent=2), flush=True)
        return 0
    return 1


__all__ = [
    "InterleavedSession", "InterleavedTurn", "POST_DIT_INSPECT_PROMPT", "REFINEMENT_TEMPLATES", "V2_QUADRANTS",
    "WorkloadSuite", "assign_dual_trace_arrivals", "build_interleaved_bench", "build_m3_active_accuracy_suite",
    "build_online_phase_shift_suite", "build_time_window_suite", "compose_weighted_suite",
    "load_burstgpt_interarrivals", "load_burstgpt_response_lengths", "load_gentd26_interarrivals", "scale_arrivals_to_qps",
]


if __name__ == "__main__":
    raise SystemExit(main())
