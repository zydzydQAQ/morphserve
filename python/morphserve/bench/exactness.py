"""Canonical `ExactnessEvaluator` enforcing Tiered Exactness Red Lines & downstream task scoring (`OWLv2`, `CLIP`, `MMVet`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from morphserve.telemetry import MIB, gpu_mem_info_mib, percentile, read_shmem_kib

DEFAULT_OWLV2_REPO = "google/owlv2-base-patch16-ensemble"
DEFAULT_CLIP_REPO = "openai/clip-vit-large-patch14"


def pil_sha256(pil_img: Any) -> str:
    """Bit-exact SHA256 digest of contiguous RGB `uint8` pixel bytes from a PIL image."""
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(pil_img.convert("RGB"), dtype=np.uint8))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def tensor_sha256(tensor: Any) -> str:
    """Bit-exact SHA256 digest of raw tensor bytes."""
    import torch

    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def compute_ssim_rgb(img_a: Any, img_b: Any) -> dict[str, Any]:
    """Compute 8x8 windowed RGB SSIM, PSNR (dB), MAE (`uint8`), and max abs pixel diff."""
    import numpy as np

    a = np.asarray(img_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        return {
            "ssim": 0.0,
            "psnr_db": 0.0,
            "mae_u8": 255.0,
            "max_abs_diff_u8": 255,
        }

    diff = np.abs(a - b)
    mae = float(diff.mean())
    max_diff = int(diff.max())
    mse = float(((a - b) ** 2).mean())
    psnr = 99.99 if mse < 1e-10 else float(10.0 * math.log10((255.0**2) / mse))

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    h, w, c = a.shape
    bh, bw = h // 8, w // 8
    if bh == 0 or bw == 0:
        mu_a, mu_b = float(a.mean()), float(b.mean())
        var_a, var_b = float(a.var()), float(b.var())
        cov = float(((a - mu_a) * (b - mu_b)).mean())
        ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    else:
        a_blk = a[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, c).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        b_blk = b[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, c).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        mu_a = a_blk.mean(axis=1)
        mu_b = b_blk.mean(axis=1)
        var_a = a_blk.var(axis=1)
        var_b = b_blk.var(axis=1)
        cov = ((a_blk - mu_a[:, None]) * (b_blk - mu_b[:, None])).mean(axis=1)
        ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
        ssim = float(ssim_map.mean())

    return {
        "ssim": round(float(ssim), 6),
        "psnr_db": round(psnr, 2),
        "mae_u8": round(mae, 4),
        "max_abs_diff_u8": max_diff,
    }


def image_pair_metrics(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two saved image files against MorphServe's Tiered Exactness Red Line."""
    from PIL import Image

    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        sha_a = pil_sha256(ia)
        sha_b = pil_sha256(ib)
        qual = compute_ssim_rgb(ia, ib)
    file_sha_a = hashlib.sha256(path_a.read_bytes()).hexdigest()
    file_sha_b = hashlib.sha256(path_b.read_bytes()).hexdigest()
    return {
        "sha256_equal": (sha_a == sha_b) or (file_sha_a == file_sha_b),
        "ssim": qual["ssim"],
        "psnr_db": qual["psnr_db"],
        "mae_u8": qual["mae_u8"],
        "max_abs_diff_u8": qual["max_abs_diff_u8"],
        "sha256_a": sha_a[:16],
        "sha256_b": sha_b[:16],
    }


_MMVET_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "by",
        "with",
        "from",
        "and",
        "or",
        "it",
        "its",
        "this",
        "that",
    }
)


_MMVET_NUM_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}


def _extract_mmvet_final_answer(text: str) -> str:
    """Strip chat/thinking wrappers and prefer the final post-`</think>` answer when present."""
    cleaned = re.sub(r"<\|(?:im_start|im_end|endoftext)\|>", " ", text or "")
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, flags=re.IGNORECASE)
        tail = re.sub(r"</?think>", " ", parts[-1], flags=re.IGNORECASE).strip()
        if tail:
            return tail
    return re.sub(r"</?think>", " ", cleaned, flags=re.IGNORECASE).strip()


def _normalize_mmvet_token(text: str) -> str:
    cleaned = text.lower().replace("%", " percent ")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", cleaned)
    # Preserve numeric minus signs (`-1`, `-5`) and numeric fractions (`5/4`) while separating punctuation.
    cleaned = re.sub(r"(?<![\s(^])-(?=\d)", " -", cleaned)
    cleaned = re.sub(r"-(?!\d)", " ", cleaned)
    cleaned = re.sub(r"(?<!\d)/|/(?!\d)", " ", cleaned)
    cleaned = re.sub(r"[^\w\s.\-/]", " ", cleaned)
    toks = [_MMVET_NUM_WORDS.get(tok, tok) for tok in cleaned.split()]
    return " ".join(toks).strip()


def _token_matches_mmvet(term_tok: str, pred_tokens: set[str]) -> bool:
    if term_tok in pred_tokens:
        return True
    if term_tok.isalpha():
        if len(term_tok) >= 4 and term_tok.endswith("s") and term_tok[:-1] in pred_tokens:
            return True
        if len(term_tok) >= 3 and f"{term_tok}s" in pred_tokens:
            return True
        if len(term_tok) >= 5 and term_tok.endswith("es") and term_tok[:-2] in pred_tokens:
            return True
        if len(term_tok) >= 3 and f"{term_tok}es" in pred_tokens:
            return True
    return False


def _mmvet_term_score(pred_norm: str, pred_tokens: set[str], term: str) -> float:
    if f" {term} " in pred_norm:
        return 1.0
    toks = term.split()
    if len(toks) == 1:
        return 1.0 if _token_matches_mmvet(toks[0], pred_tokens) else 0.0
    content = [t for t in toks if t not in _MMVET_STOPWORDS] or toks
    matched = sum(1 for t in content if _token_matches_mmvet(t, pred_tokens))
    return matched / float(len(content))


def score_mmvet_answer(prediction: str, expected_answer: str) -> float:
    """Evaluate MMVet VQA answer against `<AND>` / `<OR>` structured ground-truth rubric (`[0.0, 1.0]`).

    Extracts post-`</think>` final answers (when emitted by CoT models such as BAGEL-7B-MoT),
    normalizes number words and percentages, uses word-boundary matching for short/numeric terms
    (preserving negative signs & fractions), and computes normalized content-token recall for
    multi-word reference phrases.
    """
    if not expected_answer.strip():
        return 1.0 if _extract_mmvet_final_answer(prediction) else 0.0
    pred_clean = _normalize_mmvet_token(_extract_mmvet_final_answer(prediction))
    pred_norm = f" {pred_clean} "
    pred_tokens = set(pred_clean.split())
    or_groups = [g.strip() for g in expected_answer.split("<OR>") if g.strip()]
    if not or_groups:
        return 0.0
    best = 0.0
    for grp in or_groups:
        and_terms = [_normalize_mmvet_token(t) for t in grp.split("<AND>") if _normalize_mmvet_token(t)]
        if not and_terms:
            continue
        score = sum(_mmvet_term_score(pred_norm, pred_tokens, term) for term in and_terms) / float(len(and_terms))
        if score >= 1.0 - 1e-9:
            return 1.0
        best = max(best, score)
    return round(best, 4)


def _has_evaluator_weights(cand: Path) -> bool:
    if not (cand.is_dir() and (cand / "config.json").is_file()):
        return False
    weight_files = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    return any((cand / fn).is_file() for fn in weight_files)


def resolve_evaluator_model_dir(
    explicit_dir: Path | None,
    env_key: str,
    repo_id: str,
    *,
    allow_hf_download: bool = False,
    staging_root: Path | None = None,
) -> Path | None:
    """Resolve an evaluator model directory offline-first, with optional container `/tmp` staging."""
    basename = repo_id.split("/")[-1]
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))

    local_tmp = os.environ.get("MORPHSERVE_LOCAL_TMP", "").strip()
    if staging_root is not None:
        eff_staging = Path(staging_root)
        candidates.append(eff_staging / basename)
    else:
        env_specific = os.environ.get(env_key, "").strip()
        if env_specific:
            candidates.append(Path(env_specific))
        env_root = os.environ.get("MORPHSERVE_EVAL_MODELS_DIR", "").strip()
        if env_root:
            candidates.append(Path(env_root) / basename)
        eff_staging = Path(local_tmp) / "eval_models" if local_tmp else Path("/tmp/morphserve_eval_models")
        candidates.extend(
            (
                Path("/shared/data/MORPHSERVE/eval_models") / basename,
                Path("/shared/data/MORPHSERVE/models") / basename,
                eff_staging / basename,
            )
        )
    for cand in candidates:
        if _has_evaluator_weights(cand):
            return cand

    if not allow_hf_download:
        return None

    try:
        from huggingface_hub import snapshot_download  # type: ignore

        target = eff_staging / basename
        target.mkdir(parents=True, exist_ok=True)
        endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            endpoint=endpoint,
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*", "rust_model*"],
        )
        if _has_evaluator_weights(target):
            return target
    except Exception:
        return None
    return None


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


def _nms_boxes(dets: list[dict[str, Any]], iou_threshold: float = 0.5) -> list[dict[str, Any]]:
    ordered = sorted(dets, key=lambda d: float(d["score"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        if all(_box_iou_xyxy(cand["box"], prev["box"]) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


_CANONICAL_RGB_PROTOTYPES: dict[str, tuple[float, float, float]] = {
    "red": (210.0, 45.0, 45.0),
    "orange": (230.0, 130.0, 35.0),
    "yellow": (230.0, 215.0, 50.0),
    "green": (50.0, 175.0, 65.0),
    "blue": (45.0, 95.0, 215.0),
    "purple": (145.0, 60.0, 195.0),
    "pink": (230.0, 135.0, 180.0),
    "brown": (135.0, 85.0, 45.0),
    "black": (30.0, 30.0, 30.0),
    "white": (225.0, 225.0, 225.0),
}


def _crop_matches_color_rgb(pil_img: Any, box: Sequence[float], target_color: str) -> bool:
    import numpy as np

    color = target_color.strip().lower()
    if color not in _CANONICAL_RGB_PROTOTYPES:
        return False
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    x1 = max(0, min(w - 1, int(round(float(box[0])))))
    y1 = max(0, min(h - 1, int(round(float(box[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
    # Focus on center 60% of bounding box to reduce background bleed
    cw = max(1, int((x2 - x1) * 0.2))
    ch = max(1, int((y2 - y1) * 0.2))
    patch = arr[y1 + ch : max(y1 + ch + 1, y2 - ch), x1 + cw : max(x1 + cw + 1, x2 - cw)]
    if patch.size == 0:
        patch = arr[y1:y2, x1:x2]
    mean_rgb = patch.reshape(-1, 3).mean(axis=0)
    best_name = min(
        _CANONICAL_RGB_PROTOTYPES.keys(),
        key=lambda cname: sum((float(mean_rgb[k]) - _CANONICAL_RGB_PROTOTYPES[cname][k]) ** 2 for k in range(3)),
    )
    return best_name == color


def _check_spatial_relation(rel: str, subj_box: Sequence[float], ref_box: Sequence[float]) -> bool:
    sx = 0.5 * (float(subj_box[0]) + float(subj_box[2]))
    sy = 0.5 * (float(subj_box[1]) + float(subj_box[3]))
    rx = 0.5 * (float(ref_box[0]) + float(ref_box[2]))
    ry = 0.5 * (float(ref_box[1]) + float(ref_box[3]))
    r = rel.strip().lower()
    if r == "left of":
        return sx < rx
    if r == "right of":
        return sx > rx
    if r == "above":
        return sy < ry
    if r == "below":
        return sy > ry
    return False


class OwlV2GenEvalScorer:
    """Open-vocabulary GenEval object/count/color/position scorer (`google/owlv2-base-patch16-ensemble`)."""

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        allow_hf_download: bool = False,
        staging_root: Path | None = None,
        score_threshold: float = 0.20,
        iou_threshold: float = 0.50,
        device: str | None = None,
        detector_fn: Callable[[Any, list[str]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        self._detector_fn = detector_fn
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None
        self.backend = "unavailable_offline"

        if detector_fn is not None:
            self.backend = "custom_detector"
            return

        resolved = resolve_evaluator_model_dir(
            model_dir,
            "MORPHSERVE_OWLV2_DIR",
            DEFAULT_OWLV2_REPO,
            allow_hf_download=allow_hf_download,
            staging_root=staging_root,
        )
        if resolved is None:
            return

        try:
            import torch
            from transformers import AutoProcessor, Owlv2ForObjectDetection

            dev_str = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self._device = torch.device(dev_str)
            self._processor = AutoProcessor.from_pretrained(str(resolved), local_files_only=True)
            self._model = Owlv2ForObjectDetection.from_pretrained(str(resolved), local_files_only=True).to(self._device)
            self._model.eval()
            self.backend = "transformers_owlv2"
        except Exception:
            self._processor = None
            self._model = None
            self.backend = "unavailable_offline"

    @property
    def available(self) -> bool:
        return self._detector_fn is not None or (self._model is not None and self._processor is not None)

    def detect_queries(self, pil_img: Any, queries: list[str]) -> list[dict[str, Any]]:
        if not queries or not self.available:
            return []
        if self._detector_fn is not None:
            raw = self._detector_fn(pil_img, queries)
            return [d for d in raw if float(d.get("score", 0.0)) >= self.score_threshold]

        import inspect
        import torch

        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        with torch.inference_mode():
            try:
                inputs = self._processor(
                    text=[queries],
                    images=rgb,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
            except TypeError:
                inputs = self._processor(
                    text=[queries],
                    images=rgb,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
            inputs = {k: (v.to(self._device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
            outputs = self._model(**inputs)

            post_fn = getattr(self._processor, "post_process_grounded_object_detection", None)
            if post_fn is None and hasattr(self._processor, "image_processor"):
                post_fn = getattr(self._processor.image_processor, "post_process_object_detection", None)
            if post_fn is None:
                post_fn = getattr(self._processor, "post_process_object_detection", None)

            dets: list[dict[str, Any]] = []
            if callable(post_fn):
                try:
                    target_sizes = torch.tensor([[h, w]], device=self._device)
                    sig_params = inspect.signature(post_fn).parameters
                    post_kw: dict[str, Any] = {"outputs": outputs, "target_sizes": target_sizes}
                    if "threshold" in sig_params:
                        post_kw["threshold"] = self.score_threshold
                    elif "box_threshold" in sig_params:
                        post_kw["box_threshold"] = self.score_threshold
                    if "text_labels" in sig_params:
                        post_kw["text_labels"] = [queries]
                    processed = post_fn(**post_kw)[0]
                    boxes = processed["boxes"].detach().cpu().tolist()
                    scores = processed["scores"].detach().cpu().tolist()
                    raw_labels = processed.get("labels")
                    txt_labels = processed.get("text_labels")
                    if raw_labels is not None:
                        lbl_list = raw_labels.detach().cpu().tolist() if torch.is_tensor(raw_labels) else list(raw_labels)
                        for bx, sc, lb in zip(boxes, scores, lbl_list):
                            idx = int(lb)
                            if 0 <= idx < len(queries):
                                dets.append({"query": queries[idx], "score": float(sc), "box": [float(v) for v in bx]})
                        return dets
                    if txt_labels is not None:
                        for bx, sc, tl in zip(boxes, scores, list(txt_labels)):
                            q_str = str(tl)
                            if q_str in queries:
                                dets.append({"query": q_str, "score": float(sc), "box": [float(v) for v in bx]})
                        return dets
                except Exception:
                    dets.clear()

            # Direct tensor fallback for forward compatibility across `transformers` major versions
            probs = torch.sigmoid(outputs.logits[0])
            boxes_cxcywh = outputs.pred_boxes[0]
            scale = float(max(h, w))
            scores_max, labels_idx = probs.max(dim=-1)
            keep = torch.nonzero(scores_max >= self.score_threshold, as_tuple=False).reshape(-1)
            for k_idx in keep.tolist():
                cx, cy, bw, bh = [float(x) * scale for x in boxes_cxcywh[k_idx].detach().cpu().tolist()]
                bx = [max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh), min(float(w), cx + 0.5 * bw), min(float(h), cy + 0.5 * bh)]
                q_idx = int(labels_idx[k_idx].item())
                dets.append({"query": queries[q_idx], "score": float(scores_max[k_idx].item()), "box": bx})
            return dets

    def score_image(self, pil_img: Any, geneval_meta: dict[str, Any]) -> dict[str, Any]:
        """Verify all `include` / `exclude` / `color` / `position` GenEval clauses on `pil_img`."""
        tag = str(geneval_meta.get("tag", "unknown"))
        if not self.available:
            return {"available": False, "backend": self.backend, "tag": tag, "score": None}

        includes = list(geneval_meta.get("include") or [])
        excludes = list(geneval_meta.get("exclude") or [])
        queries: list[str] = []
        for clause in includes + excludes:
            cls_name = str(clause["class"]).strip()
            q_base = f"a photo of a {cls_name}"
            if q_base not in queries:
                queries.append(q_base)
            if clause.get("color"):
                q_col = f"a photo of a {str(clause['color']).strip()} {cls_name}"
                if q_col not in queries:
                    queries.append(q_col)

        raw_dets = self.detect_queries(pil_img, queries)
        by_query: dict[str, list[dict[str, Any]]] = {}
        for q in queries:
            by_query[q] = _nms_boxes([d for d in raw_dets if d["query"] == q], iou_threshold=self.iou_threshold)

        matched_by_clause: list[list[dict[str, Any]]] = []
        clauses_ok = True

        for clause in includes:
            cls_name = str(clause["class"]).strip()
            req_count = int(clause.get("count", 1))
            base_boxes = list(by_query.get(f"a photo of a {cls_name}", []))

            color = clause.get("color")
            if color:
                col_q = f"a photo of a {str(color).strip()} {cls_name}"
                col_boxes = list(by_query.get(col_q, []))
                rgb_boxes = [b for b in base_boxes if _crop_matches_color_rgb(pil_img, b["box"], str(color))]
                cands = _nms_boxes(col_boxes + rgb_boxes, iou_threshold=self.iou_threshold)
            else:
                cands = base_boxes

            pos = clause.get("position")
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                rel_str, ref_idx = str(pos[0]), int(pos[1])
                ref_boxes = matched_by_clause[ref_idx] if 0 <= ref_idx < len(matched_by_clause) else []
                if not ref_boxes:
                    cands = []
                else:
                    cands = [
                        b for b in cands if any(_check_spatial_relation(rel_str, b["box"], rb["box"]) for rb in ref_boxes)
                    ]

            matched_by_clause.append(cands)
            if len(cands) < req_count:
                clauses_ok = False

        for exc in excludes:
            cls_name = str(exc["class"]).strip()
            max_disallowed = int(exc.get("count", 1))
            found = by_query.get(f"a photo of a {cls_name}", [])
            if len(found) >= max_disallowed:
                clauses_ok = False

        return {
            "available": True,
            "backend": self.backend,
            "tag": tag,
            "score": 1.0 if clauses_ok else 0.0,
        }


class ClipEditingScorer:
    """Prompt-image (`CLIP-T`) & source-image (`CLIP-I`) alignment scorer (`openai/clip-vit-large-patch14`)."""

    def __init__(
        self,
        model_dir: Path | None = None,
        *,
        allow_hf_download: bool = False,
        staging_root: Path | None = None,
        device: str | None = None,
        image_embed_fn: Callable[[Any], Any] | None = None,
        text_embed_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self._image_embed_fn = image_embed_fn
        self._text_embed_fn = text_embed_fn
        self._processor: Any = None
        self._model: Any = None
        self._device: Any = None
        self.backend = "unavailable_offline"

        if image_embed_fn is not None and text_embed_fn is not None:
            self.backend = "custom_clip"
            return

        resolved = resolve_evaluator_model_dir(
            model_dir,
            "MORPHSERVE_CLIP_DIR",
            DEFAULT_CLIP_REPO,
            allow_hf_download=allow_hf_download,
            staging_root=staging_root,
        )
        if resolved is None:
            return

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            dev_str = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self._device = torch.device(dev_str)
            self._processor = CLIPProcessor.from_pretrained(str(resolved), local_files_only=True)
            self._model = CLIPModel.from_pretrained(str(resolved), local_files_only=True).to(self._device)
            self._model.eval()
            self.backend = "transformers_clip"
        except Exception:
            self._processor = None
            self._model = None
            self.backend = "unavailable_offline"

    @property
    def available(self) -> bool:
        return (self._image_embed_fn is not None and self._text_embed_fn is not None) or (
            self._model is not None and self._processor is not None
        )

    def _l2_norm_np(self, vec: Any) -> Any:
        import numpy as np

        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        nrm = float(np.linalg.norm(arr))
        return arr / nrm if nrm > 1e-12 else arr

    def embed_image(self, pil_img: Any) -> Any | None:
        if not self.available:
            return None
        rgb = pil_img.convert("RGB")
        if self._image_embed_fn is not None:
            return self._l2_norm_np(self._image_embed_fn(rgb))

        import torch

        with torch.inference_mode():
            inp = self._processor(images=rgb, return_tensors="pt")
            inp = {k: (v.to(self._device) if torch.is_tensor(v) else v) for k, v in inp.items()}
            raw = self._model.get_image_features(**inp)
            feat = raw if torch.is_tensor(raw) else getattr(raw, "image_embeds", getattr(raw, "pooler_output", raw[0]))
            return self._l2_norm_np(feat[0].detach().float().cpu().numpy())

    def embed_text(self, prompt: str) -> Any | None:
        if not self.available:
            return None
        if self._text_embed_fn is not None:
            return self._l2_norm_np(self._text_embed_fn(prompt))

        import torch

        with torch.inference_mode():
            inp = self._processor(text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt")
            inp = {k: (v.to(self._device) if torch.is_tensor(v) else v) for k, v in inp.items()}
            raw = self._model.get_text_features(**inp)
            feat = raw if torch.is_tensor(raw) else getattr(raw, "text_embeds", getattr(raw, "pooler_output", raw[0]))
            return self._l2_norm_np(feat[0].detach().float().cpu().numpy())

    def score_edit_turn(
        self,
        gen_img: Any,
        prompt: str,
        source_img: Any | None = None,
    ) -> dict[str, Any]:
        if not self.available:
            return {"available": False, "backend": self.backend, "clip_t_pct": None, "clip_i_pct": None}
        import numpy as np

        e_img = self.embed_image(gen_img)
        e_txt = self.embed_text(prompt)
        clip_t = max(0.0, float(np.dot(e_img, e_txt))) * 100.0
        clip_i: float | None = None
        if source_img is not None:
            e_src = self.embed_image(source_img)
            clip_i = round(max(0.0, float(np.dot(e_img, e_src))) * 100.0, 4)
        return {
            "available": True,
            "backend": self.backend,
            "clip_t_pct": round(clip_t, 4),
            "clip_i_pct": clip_i,
        }

    def pair_similarity_pct(self, img_a: Any, img_b: Any) -> float | None:
        if not self.available:
            return None
        import numpy as np

        ea = self.embed_image(img_a)
        eb = self.embed_image(img_b)
        return round(max(0.0, float(np.dot(ea, eb))) * 100.0, 4)


@dataclass
class ExactnessEvaluator:
    """Deep verification module enforcing Tier-1 Bit-Exact SHA256, Tier-2 Zero-Approx SSIM & task scores."""

    min_tier2_ssim: float = 0.99
    min_chained_ssim: float = 0.96
    owlv2_model_dir: Path | None = None
    clip_model_dir: Path | None = None
    allow_hf_download: bool = False
    staging_root: Path | None = None
    bench_root: Path | None = None
    owlv2_scorer: OwlV2GenEvalScorer | None = field(default=None, repr=False)
    clip_scorer: ClipEditingScorer | None = field(default=None, repr=False)

    def _get_owlv2(self) -> OwlV2GenEvalScorer:
        if self.owlv2_scorer is None:
            self.owlv2_scorer = OwlV2GenEvalScorer(
                model_dir=self.owlv2_model_dir,
                allow_hf_download=self.allow_hf_download,
                staging_root=self.staging_root,
            )
        return self.owlv2_scorer

    def _get_clip(self) -> ClipEditingScorer:
        if self.clip_scorer is None:
            self.clip_scorer = ClipEditingScorer(
                model_dir=self.clip_model_dir,
                allow_hf_download=self.allow_hf_download,
                staging_root=self.staging_root,
            )
        return self.clip_scorer

    def verify_tier1_bit_exact(self, ref_img: Any, cand_img: Any) -> dict[str, Any]:
        """Tier-1 Red Line (`TriPool-VMM`, Dual-Path Morphing, Preemptive Scheduling): 100% SHA256 match."""
        sha_r = pil_sha256(ref_img)
        sha_c = pil_sha256(cand_img)
        return {
            "tier": "tier1_bit_exact",
            "pass": sha_r == sha_c,
            "sha256_ref": sha_r,
            "sha256_cand": sha_c,
        }

    def verify_tier2_image_pair(self, path_ref: Path, path_cand: Path, *, chained_turn: bool = False) -> dict[str, Any]:
        """Tier-2 Red Line (`Cascade-CFG`, `GpuInPlaceLoopback`): mathematical equivalence (`SSIM >= threshold`)."""
        m = image_pair_metrics(path_ref, path_cand)
        thresh = self.min_chained_ssim if chained_turn else self.min_tier2_ssim
        m["pass"] = bool(m["sha256_equal"] or float(m["ssim"]) >= thresh)
        return m

    def evaluate_parity_and_quality(
        self,
        sessions: Sequence[Any],
        ref_outcomes: Sequence[dict[str, Any]],
        cand_outcomes: Sequence[dict[str, Any]],
        *,
        bench_root: Path | None = None,
        strict_ssim_1: bool = False,
    ) -> dict[str, Any]:
        """Compare `monolithic_dp` (`ref`) vs `morphserve` (`cand`) across AR/post-DiT AR parity, SSIM, MMVet, OWLv2 & CLIP."""
        from PIL import Image

        eff_bench_root = Path(bench_root) if bench_root is not None else self.bench_root
        owlv2 = self._get_owlv2()
        clip = self._get_clip()

        ref_by_id = {r["session_id"]: r for r in ref_outcomes}
        cand_by_id = {c["session_id"]: c for c in cand_outcomes}

        matched_sessions = 0
        ref_ok_sessions = 0
        cand_ok_sessions = 0
        cand_missing_or_failed_sessions = 0
        ar_total = 0
        ar_exact = 0
        post_dit_ar_total = 0
        post_dit_ar_exact = 0
        mmvet_ref_scores: list[float] = []
        mmvet_cand_scores: list[float] = []

        img_metrics: list[dict[str, Any]] = []
        turn0_ssims: list[float] = []
        chained_ssims: list[float] = []
        co_creation_ssims: list[float] = []
        edit_turn_ssims: dict[int, list[float]] = {}

        geneval_ref_scores: list[float] = []
        geneval_cand_scores: list[float] = []
        geneval_by_tag: dict[str, dict[str, list[float]]] = {}
        geneval_pairs: list[dict[str, Any]] = []

        clip_t_ref_list: list[float] = []
        clip_t_cand_list: list[float] = []
        clip_i_ref_list: list[float] = []
        clip_i_cand_list: list[float] = []
        clip_pair_sims: list[float] = []

        for sess in sessions:
            sid = sess.session_id
            ro = ref_by_id.get(sid)
            co = cand_by_id.get(sid)
            ref_ok = bool(ro and ro.get("status") == "ok")
            cand_ok = bool(co and co.get("status") == "ok")
            if ref_ok:
                ref_ok_sessions += 1
            if cand_ok:
                cand_ok_sessions += 1
            if ref_ok and not cand_ok:
                cand_missing_or_failed_sessions += 1
            if not (ref_ok and cand_ok):
                continue
            matched_sessions += 1

            dit_turn_indices = [int(t.turn_idx) for t in sess.turns if t.modality_plan != "ar_only"]
            first_dit_turn_idx = min(dit_turn_indices) if dit_turn_indices else None

            r_txts = list(ro.get("ar_texts") or [])
            c_txts = list(co.get("ar_texts") or [])
            ar_turns = [t for t in sess.turns if t.modality_plan in ("ar_only", "cot_then_dit")]
            n_ar_cmp = max(len(r_txts), len(c_txts))
            for idx in range(n_ar_cmp):
                rt = r_txts[idx] if idx < len(r_txts) else None
                ct = c_txts[idx] if idx < len(c_txts) else None
                ar_t = ar_turns[idx] if idx < len(ar_turns) else None
                is_post_dit_ar = bool(
                    ar_t is not None
                    and (
                        bool(getattr(ar_t, "use_prev_image", False))
                        or (first_dit_turn_idx is not None and int(ar_t.turn_idx) > first_dit_turn_idx)
                    )
                )
                ar_total += 1
                matched_txt = (rt is not None) and (ct is not None) and (rt == ct)
                if matched_txt:
                    ar_exact += 1
                if is_post_dit_ar:
                    post_dit_ar_total += 1
                    if matched_txt:
                        post_dit_ar_exact += 1
                if ar_t is not None and ar_t.expected_answer and rt is not None and ct is not None:
                    exp = ar_t.expected_answer
                    mmvet_ref_scores.append(score_mmvet_answer(rt, exp))
                    mmvet_cand_scores.append(score_mmvet_answer(ct, exp))

            dit_turns = [t for t in sess.turns if t.modality_plan != "ar_only"]
            src_pil = None
            if eff_bench_root is not None and sess.turns and sess.turns[0].image_paths:
                src_p = eff_bench_root / sess.turns[0].image_paths[0]
                if src_p.is_file():
                    with Image.open(src_p) as raw_src:
                        src_pil = raw_src.convert("RGB")
                        src_pil.load()

            r_imgs = list(ro.get("image_paths_out") or [])
            c_imgs = list(co.get("image_paths_out") or [])
            prev_ref_pil = None
            for img_idx, (rp_str, cp_str) in enumerate(zip(r_imgs, c_imgs)):
                rp, cp = Path(rp_str), Path(cp_str)
                if not (rp.is_file() and cp.is_file()):
                    continue
                d_turn = dit_turns[img_idx] if img_idx < len(dit_turns) else None
                has_shared_or_loopback = bool(
                    img_idx > 0
                    or (
                        d_turn is not None
                        and (
                            d_turn.modality_plan == "cot_then_dit"
                            or int(d_turn.turn_idx) > 0
                            or bool(getattr(d_turn, "use_prev_image", False))
                        )
                    )
                )
                pair_m = self.verify_tier2_image_pair(rp, cp, chained_turn=has_shared_or_loopback)
                img_metrics.append(pair_m)
                if str(getattr(sess, "source_dataset", "")) == "geneval" and img_idx == 0:
                    gv_pair = {k: v for k, v in pair_m.items() if k != "pass"}
                    gv_pair["session_id"] = sid
                    geneval_pairs.append(gv_pair)
                if has_shared_or_loopback:
                    chained_ssims.append(float(pair_m["ssim"]))
                else:
                    turn0_ssims.append(float(pair_m["ssim"]))

                if str(getattr(sess, "quadrant", "")) == "interleaved_co_creation":
                    co_creation_ssims.append(float(pair_m["ssim"]))

                if d_turn is not None and d_turn.modality_plan == "dit_edit":
                    edit_turn_ssims.setdefault(int(d_turn.turn_idx), []).append(float(pair_m["ssim"]))

                need_open_imgs = (
                    (d_turn is not None and d_turn.geneval_meta and owlv2.available)
                    or (d_turn is not None and d_turn.modality_plan == "dit_edit" and clip.available)
                    or (clip.available and img_idx + 1 < len(dit_turns))
                )
                if need_open_imgs:
                    with Image.open(rp) as rim, Image.open(cp) as cim:
                        r_rgb = rim.convert("RGB")
                        r_rgb.load()
                        c_rgb = cim.convert("RGB")
                        c_rgb.load()
                    if d_turn is not None and d_turn.geneval_meta and owlv2.available:
                        gr = owlv2.score_image(r_rgb, d_turn.geneval_meta)
                        gc_res = owlv2.score_image(c_rgb, d_turn.geneval_meta)
                        if gr["score"] is not None and gc_res["score"] is not None:
                            geneval_ref_scores.append(float(gr["score"]))
                            geneval_cand_scores.append(float(gc_res["score"]))
                            tg = str(gr["tag"])
                            slot = geneval_by_tag.setdefault(tg, {"ref": [], "cand": []})
                            slot["ref"].append(float(gr["score"]))
                            slot["cand"].append(float(gc_res["score"]))
                    if d_turn is not None and d_turn.modality_plan == "dit_edit" and clip.available:
                        eff_src = src_pil if src_pil is not None else prev_ref_pil
                        cr = clip.score_edit_turn(r_rgb, d_turn.prompt, source_img=eff_src)
                        cc = clip.score_edit_turn(c_rgb, d_turn.prompt, source_img=eff_src)
                        if cr["clip_t_pct"] is not None and cc["clip_t_pct"] is not None:
                            clip_t_ref_list.append(float(cr["clip_t_pct"]))
                            clip_t_cand_list.append(float(cc["clip_t_pct"]))
                        if cr["clip_i_pct"] is not None and cc["clip_i_pct"] is not None:
                            clip_i_ref_list.append(float(cr["clip_i_pct"]))
                            clip_i_cand_list.append(float(cc["clip_i_pct"]))
                        ps = clip.pair_similarity_pct(r_rgb, c_rgb)
                        if ps is not None:
                            clip_pair_sims.append(ps)
                    prev_ref_pil = r_rgb

        exact_pct = round(100.0 * ar_exact / max(1, ar_total), 2) if ar_total > 0 else 100.0
        post_dit_ar_exact_pct = (
            round(100.0 * post_dit_ar_exact / max(1, post_dit_ar_total), 2) if post_dit_ar_total > 0 else 100.0
        )
        mean_ssim = round(sum(m["ssim"] for m in img_metrics) / max(1, len(img_metrics)), 6) if img_metrics else 1.0
        min_ssim = round(min((m["ssim"] for m in img_metrics), default=1.0), 6)
        sha256_exact_count = sum(1 for m in img_metrics if m.get("sha256_equal"))
        sha256_exact_pct = (
            round(100.0 * sha256_exact_count / max(1, len(img_metrics)), 2) if img_metrics else 100.0
        )
        min_t0_ssim = round(min(turn0_ssims, default=1.0), 6)
        mean_t0_ssim = round(sum(turn0_ssims) / len(turn0_ssims), 6) if turn0_ssims else 1.0
        min_chained_ssim_obs = round(min(chained_ssims, default=1.0), 6)
        mean_chained_ssim_obs = round(sum(chained_ssims) / len(chained_ssims), 6) if chained_ssims else 1.0
        mean_cocreate_ssim = round(sum(co_creation_ssims) / len(co_creation_ssims), 6) if co_creation_ssims else 1.0
        min_cocreate_ssim = round(min(co_creation_ssims, default=1.0), 6)

        ref_mmvet = round(100.0 * sum(mmvet_ref_scores) / max(1, len(mmvet_ref_scores)), 2) if mmvet_ref_scores else 0.0
        cand_mmvet = (
            round(100.0 * sum(mmvet_cand_scores) / max(1, len(mmvet_cand_scores)), 2) if mmvet_cand_scores else 0.0
        )
        delta_mmvet = round(cand_mmvet - ref_mmvet, 2)

        ref_gv = (
            round(100.0 * sum(geneval_ref_scores) / len(geneval_ref_scores), 2) if geneval_ref_scores else None
        )
        cand_gv = (
            round(100.0 * sum(geneval_cand_scores) / len(geneval_cand_scores), 2) if geneval_cand_scores else None
        )
        delta_gv = round(cand_gv - ref_gv, 2) if (ref_gv is not None and cand_gv is not None) else None
        gv_tags_summary = {
            tg: {
                "count": len(vals["ref"]),
                "ref_pct": round(100.0 * sum(vals["ref"]) / max(1, len(vals["ref"])), 2),
                "morphserve_pct": round(100.0 * sum(vals["cand"]) / max(1, len(vals["cand"])), 2),
            }
            for tg, vals in sorted(geneval_by_tag.items())
        }

        clip_t_ref = round(sum(clip_t_ref_list) / len(clip_t_ref_list), 3) if clip_t_ref_list else None
        clip_t_cand = round(sum(clip_t_cand_list) / len(clip_t_cand_list), 3) if clip_t_cand_list else None
        clip_t_delta = round(clip_t_cand - clip_t_ref, 3) if (clip_t_ref is not None and clip_t_cand is not None) else None
        clip_i_ref = round(sum(clip_i_ref_list) / len(clip_i_ref_list), 3) if clip_i_ref_list else None
        clip_i_cand = round(sum(clip_i_cand_list) / len(clip_i_cand_list), 3) if clip_i_cand_list else None
        clip_i_delta = round(clip_i_cand - clip_i_ref, 3) if (clip_i_ref is not None and clip_i_cand is not None) else None
        clip_pair_mean = round(sum(clip_pair_sims) / len(clip_pair_sims), 3) if clip_pair_sims else None

        if strict_ssim_1:
            ssim_ok = (min_ssim >= 1.0 - 1e-6) and (mean_ssim >= 1.0 - 1e-6)
        else:
            ssim_ok = (
                (mean_t0_ssim >= self.min_tier2_ssim)
                and (min_t0_ssim >= min(self.min_tier2_ssim, 0.985))
                and (mean_chained_ssim_obs >= self.min_chained_ssim)
                and (min_chained_ssim_obs >= min(self.min_chained_ssim, 0.90))
            )
        gv_ok = True if delta_gv is None else (cand_gv >= ref_gv - 2.5)
        clip_ok = True if clip_t_delta is None else (abs(clip_t_delta) <= 0.5)
        has_matched = (matched_sessions > 0) or (len(sessions) == 0)

        return {
            "matched_sessions": matched_sessions,
            "ref_ok_sessions": ref_ok_sessions,
            "cand_ok_sessions": cand_ok_sessions,
            "cand_missing_or_failed_sessions": cand_missing_or_failed_sessions,
            "strict_ssim_1_gate": bool(strict_ssim_1),
            "ar_turns_compared": ar_total,
            "ar_greedy_exact_match_pct": exact_pct,
            "post_dit_ar_turns_compared": post_dit_ar_total,
            "post_dit_ar_exact_match_pct": post_dit_ar_exact_pct,
            "images_compared": len(img_metrics),
            "image_sha256_exact_count": sha256_exact_count,
            "image_sha256_exact_pct": sha256_exact_pct,
            "image_mean_ssim": mean_ssim,
            "image_min_ssim": min_ssim,
            "turn0_mean_ssim": mean_t0_ssim,
            "turn0_min_ssim": min_t0_ssim,
            "chained_multiturn_mean_ssim": mean_chained_ssim_obs,
            "chained_multiturn_min_ssim": min_chained_ssim_obs,
            "co_creation_images_compared": len(co_creation_ssims),
            "co_creation_mean_ssim": mean_cocreate_ssim,
            "co_creation_min_ssim": min_cocreate_ssim,
            "edit_per_turn_mean_ssim": {
                f"turn_{ti}": round(sum(vals) / len(vals), 6) for ti, vals in sorted(edit_turn_ssims.items())
            },
            "mmvet_ref_score_pct": ref_mmvet,
            "mmvet_morphserve_score_pct": cand_mmvet,
            "mmvet_delta_pct": delta_mmvet,
            "owlv2_backend": owlv2.backend,
            "geneval_evaluated": len(geneval_ref_scores),
            "geneval_ref_score_pct": ref_gv,
            "geneval_morphserve_score_pct": cand_gv,
            "geneval_delta_pct": delta_gv,
            "geneval_by_tag": gv_tags_summary,
            "geneval_sessions": len(geneval_pairs),
            "geneval_sha256_exact_count": sum(1 for m in geneval_pairs if m.get("sha256_equal")),
            "geneval_pairs": geneval_pairs,
            "clip_backend": clip.backend,
            "edit_turns_evaluated": len(clip_t_ref_list),
            "clip_t_ref_pct": clip_t_ref,
            "clip_t_morphserve_pct": clip_t_cand,
            "clip_t_delta_pct": clip_t_delta,
            "clip_i_ref_pct": clip_i_ref,
            "clip_i_morphserve_pct": clip_i_cand,
            "clip_i_delta_pct": clip_i_delta,
            "clip_pair_mean_sim_pct": clip_pair_mean,
            "lossless_pass": bool(
                has_matched
                and cand_missing_or_failed_sessions == 0
                and exact_pct == 100.0
                and post_dit_ar_exact_pct == 100.0
                and ssim_ok
                and abs(delta_mmvet) <= 0.2
                and gv_ok
                and clip_ok
            ),
        }


__all__ = [
    "ClipEditingScorer",
    "DEFAULT_CLIP_REPO",
    "DEFAULT_OWLV2_REPO",
    "ExactnessEvaluator",
    "MIB",
    "OwlV2GenEvalScorer",
    "compute_ssim_rgb",
    "gpu_mem_info_mib",
    "image_pair_metrics",
    "percentile",
    "pil_sha256",
    "read_shmem_kib",
    "resolve_evaluator_model_dir",
    "score_mmvet_answer",
    "tensor_sha256",
]
