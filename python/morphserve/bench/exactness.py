"""Canonical `ExactnessEvaluator` enforcing Tiered Exactness Red Lines & downstream task scoring (`OWLv2`, `CLIP`, `MMVet`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import inspect
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from morphserve.telemetry import MIB, gpu_mem_info_mib, percentile, read_shmem_kib

DEFAULT_OWLV2_REPO = "google/owlv2-base-patch16-ensemble"
DEFAULT_CLIP_REPO = "openai/clip-vit-large-patch14"

_MMVET_STOPWORDS = frozenset(
    {"a", "an", "the", "is", "are", "was", "were", "be", "in", "on", "at", "to", "of", "for", "by", "with", "from", "and", "or", "it", "its", "this", "that"}
)
_MMVET_NUM_WORDS: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
}
_CANONICAL_RGB_PROTOTYPES: dict[str, tuple[float, float, float]] = {
    "red": (210.0, 45.0, 45.0), "orange": (230.0, 130.0, 35.0), "yellow": (230.0, 215.0, 50.0),
    "green": (50.0, 175.0, 65.0), "blue": (45.0, 95.0, 215.0), "purple": (145.0, 60.0, 195.0),
    "pink": (230.0, 135.0, 180.0), "brown": (135.0, 85.0, 45.0), "black": (30.0, 30.0, 30.0),
    "white": (225.0, 225.0, 225.0),
}


def pil_sha256(pil_img: Any) -> str:
    """Bit-exact SHA256 digest of contiguous RGB `uint8` pixel bytes from a PIL image."""
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(np.asarray(pil_img.convert("RGB"), dtype=np.uint8)).tobytes()).hexdigest()


def tensor_sha256(tensor: Any) -> str:
    """Bit-exact SHA256 digest of raw tensor bytes."""
    import torch

    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def compute_ssim_rgb(img_a: Any, img_b: Any) -> dict[str, Any]:
    """Compute 8x8 windowed RGB SSIM, PSNR (dB), MAE (`uint8`), and max abs pixel diff."""
    import numpy as np

    a = np.asarray(img_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        return {"ssim": 0.0, "psnr_db": 0.0, "mae_u8": 255.0, "max_abs_diff_u8": 255}

    diff = np.abs(a - b)
    mse = float(((a - b) ** 2).mean())
    psnr = 99.99 if mse < 1e-10 else float(10.0 * math.log10((255.0**2) / mse))
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    h, w, c = a.shape
    bh, bw = h // 8, w // 8
    if bh == 0 or bw == 0:
        mu_a, mu_b, var_a, var_b = float(a.mean()), float(b.mean()), float(a.var()), float(b.var())
        cov = float(((a - mu_a) * (b - mu_b)).mean())
        ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    else:
        a_blk = a[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, c).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        b_blk = b[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, c).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        mu_a, mu_b = a_blk.mean(axis=1), b_blk.mean(axis=1)
        var_a, var_b = a_blk.var(axis=1), b_blk.var(axis=1)
        cov = ((a_blk - mu_a[:, None]) * (b_blk - mu_b[:, None])).mean(axis=1)
        ssim = float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))).mean())

    return {
        "ssim": round(float(ssim), 6),
        "psnr_db": round(psnr, 2),
        "mae_u8": round(float(diff.mean()), 4),
        "max_abs_diff_u8": int(diff.max()),
    }


def image_pair_metrics(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two saved image files against MorphServe's Tiered Exactness Red Line."""
    from PIL import Image

    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        sha_a, sha_b, qual = pil_sha256(ia), pil_sha256(ib), compute_ssim_rgb(ia, ib)
    f_a = hashlib.sha256(path_a.read_bytes()).hexdigest()
    f_b = hashlib.sha256(path_b.read_bytes()).hexdigest()
    return {
        "sha256_equal": (sha_a == sha_b) or (f_a == f_b),
        **qual,
        "sha256_a": sha_a[:16],
        "sha256_b": sha_b[:16],
    }


def _extract_mmvet_final_answer(text: str) -> str:
    cleaned = re.sub(r"<\|(?:im_start|im_end|endoftext)\|>", " ", text or "")
    if "</think>" in cleaned.lower():
        tail = re.sub(r"</?think>", " ", re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1], flags=re.IGNORECASE).strip()
        if tail:
            return tail
    return re.sub(r"</?think>", " ", cleaned, flags=re.IGNORECASE).strip()


def _normalize_mmvet_token(text: str) -> str:
    cleaned = text.lower().replace("%", " percent ")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", cleaned)
    cleaned = re.sub(r"(?<![\s(^])-(?=\d)", " -", cleaned)
    cleaned = re.sub(r"-(?!\d)", " ", cleaned)
    cleaned = re.sub(r"(?<!\d)/|/(?!\d)", " ", cleaned)
    cleaned = re.sub(r"[^\w\s.\-/]", " ", cleaned)
    return " ".join(_MMVET_NUM_WORDS.get(tok, tok) for tok in cleaned.split()).strip()


def _token_matches_mmvet(term_tok: str, pred_tokens: set[str]) -> bool:
    if term_tok in pred_tokens:
        return True
    if not term_tok.isalpha():
        return False
    return (
        (len(term_tok) >= 4 and term_tok.endswith("s") and term_tok[:-1] in pred_tokens)
        or (len(term_tok) >= 3 and f"{term_tok}s" in pred_tokens)
        or (len(term_tok) >= 5 and term_tok.endswith("es") and term_tok[:-2] in pred_tokens)
        or (len(term_tok) >= 3 and f"{term_tok}es" in pred_tokens)
    )


def _mmvet_term_score(pred_norm: str, pred_tokens: set[str], term: str) -> float:
    if f" {term} " in pred_norm:
        return 1.0
    toks = term.split()
    if len(toks) == 1:
        return 1.0 if _token_matches_mmvet(toks[0], pred_tokens) else 0.0
    content = [t for t in toks if t not in _MMVET_STOPWORDS] or toks
    return sum(1 for t in content if _token_matches_mmvet(t, pred_tokens)) / float(len(content))


def score_mmvet_answer(prediction: str, expected_answer: str) -> float:
    """Evaluate MMVet VQA answer against `<AND>` / `<OR>` structured ground-truth rubric (`[0.0, 1.0]`)."""
    if not expected_answer.strip():
        return 1.0 if _extract_mmvet_final_answer(prediction) else 0.0
    pred_clean = _normalize_mmvet_token(_extract_mmvet_final_answer(prediction))
    pred_norm, pred_tokens = f" {pred_clean} ", set(pred_clean.split())
    or_groups = [g.strip() for g in expected_answer.split("<OR>") if g.strip()]
    best = 0.0
    for grp in or_groups:
        and_terms = [nt for t in grp.split("<AND>") if (nt := _normalize_mmvet_token(t))]
        if not and_terms:
            continue
        score = sum(_mmvet_term_score(pred_norm, pred_tokens, term) for term in and_terms) / float(len(and_terms))
        if score >= 1.0 - 1e-9:
            return 1.0
        best = max(best, score)
    return round(best, 4)


def _has_evaluator_weights(cand: Path) -> bool:
    return cand.is_dir() and (cand / "config.json").is_file() and any(
        (cand / fn).is_file()
        for fn in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")
    )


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
    candidates: list[Path] = [Path(explicit_dir)] if explicit_dir is not None else []
    local_tmp = os.environ.get("MORPHSERVE_LOCAL_TMP", "").strip()
    if staging_root is not None:
        eff_staging = Path(staging_root)
        candidates.append(eff_staging / basename)
    else:
        if env_specific := os.environ.get(env_key, "").strip():
            candidates.append(Path(env_specific))
        if env_root := os.environ.get("MORPHSERVE_EVAL_MODELS_DIR", "").strip():
            candidates.append(Path(env_root) / basename)
        eff_staging = Path(local_tmp) / "eval_models" if local_tmp else Path("/tmp/morphserve_eval_models")
        candidates.extend((
            Path("/shared/data/MORPHSERVE/eval_models") / basename,
            Path("/shared/data/MORPHSERVE/models") / basename,
            eff_staging / basename,
        ))
    for cand in candidates:
        if _has_evaluator_weights(cand):
            return cand
    if not allow_hf_download:
        return None
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        target = eff_staging / basename
        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*", "rust_model*"],
        )
        return target if _has_evaluator_weights(target) else None
    except Exception:
        return None


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))) * max(
        0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    )
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


def _nms_boxes(dets: list[dict[str, Any]], iou_threshold: float = 0.5) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for cand in sorted(dets, key=lambda d: float(d["score"]), reverse=True):
        if all(_box_iou_xyxy(cand["box"], prev["box"]) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def _crop_matches_color_rgb(pil_img: Any, box: Sequence[float], target_color: str) -> bool:
    import numpy as np

    color = target_color.strip().lower()
    if color not in _CANONICAL_RGB_PROTOTYPES:
        return False
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    x1, y1 = max(0, min(w - 1, int(round(float(box[0]))))), max(0, min(h - 1, int(round(float(box[1])))))
    x2, y2 = max(x1 + 1, min(w, int(round(float(box[2]))))), max(y1 + 1, min(h, int(round(float(box[3])))))
    cw, ch = max(1, int((x2 - x1) * 0.2)), max(1, int((y2 - y1) * 0.2))
    patch = arr[y1 + ch : max(y1 + ch + 1, y2 - ch), x1 + cw : max(x1 + cw + 1, x2 - cw)]
    if patch.size == 0:
        patch = arr[y1:y2, x1:x2]
    mean_rgb = patch.reshape(-1, 3).mean(axis=0)
    best = min(
        _CANONICAL_RGB_PROTOTYPES,
        key=lambda cname: sum((float(mean_rgb[k]) - _CANONICAL_RGB_PROTOTYPES[cname][k]) ** 2 for k in range(3)),
    )
    return best == color


def _check_spatial_relation(rel: str, subj_box: Sequence[float], ref_box: Sequence[float]) -> bool:
    sx, sy = 0.5 * (float(subj_box[0]) + float(subj_box[2])), 0.5 * (float(subj_box[1]) + float(subj_box[3]))
    rx, ry = 0.5 * (float(ref_box[0]) + float(ref_box[2])), 0.5 * (float(ref_box[1]) + float(ref_box[3]))
    return {"left of": sx < rx, "right of": sx > rx, "above": sy < ry, "below": sy > ry}.get(rel.strip().lower(), False)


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
        self.score_threshold, self.iou_threshold, self._detector_fn = float(score_threshold), float(iou_threshold), detector_fn
        self._processor = self._model = self._device = None
        self.backend = "unavailable_offline"
        if detector_fn is not None:
            self.backend = "custom_detector"
            return
        resolved = resolve_evaluator_model_dir(
            model_dir, "MORPHSERVE_OWLV2_DIR", DEFAULT_OWLV2_REPO, allow_hf_download=allow_hf_download, staging_root=staging_root
        )
        if resolved is None:
            return
        try:
            import torch
            from transformers import AutoProcessor, Owlv2ForObjectDetection

            self._device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
            self._processor = AutoProcessor.from_pretrained(str(resolved), local_files_only=True)
            self._model = Owlv2ForObjectDetection.from_pretrained(str(resolved), local_files_only=True).to(self._device)
            self._model.eval()
            self.backend = "transformers_owlv2"
        except Exception:
            self._processor = self._model = None
            self.backend = "unavailable_offline"

    @property
    def available(self) -> bool:
        return self._detector_fn is not None or (self._model is not None and self._processor is not None)

    def detect_queries(self, pil_img: Any, queries: list[str]) -> list[dict[str, Any]]:
        if not queries or not self.available:
            return []
        if self._detector_fn is not None:
            return [d for d in self._detector_fn(pil_img, queries) if float(d.get("score", 0.0)) >= self.score_threshold]

        import torch

        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        with torch.inference_mode():
            try:
                inputs = self._processor(text=[queries], images=rgb, padding="max_length", truncation=True, return_tensors="pt")
            except TypeError:
                inputs = self._processor(text=[queries], images=rgb, padding=True, truncation=True, return_tensors="pt")
            inputs = {k: (v.to(self._device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
            outputs = self._model(**inputs)

            post_fn = getattr(self._processor, "post_process_grounded_object_detection", None)
            if post_fn is None and hasattr(self._processor, "image_processor"):
                post_fn = getattr(self._processor.image_processor, "post_process_object_detection", None)
            post_fn = post_fn or getattr(self._processor, "post_process_object_detection", None)

            if callable(post_fn):
                try:
                    sig = inspect.signature(post_fn).parameters
                    post_kw: dict[str, Any] = {"outputs": outputs, "target_sizes": torch.tensor([[h, w]], device=self._device)}
                    if "threshold" in sig:
                        post_kw["threshold"] = self.score_threshold
                    elif "box_threshold" in sig:
                        post_kw["box_threshold"] = self.score_threshold
                    if "text_labels" in sig:
                        post_kw["text_labels"] = [queries]
                    proc = post_fn(**post_kw)[0]
                    boxes, scores = proc["boxes"].detach().cpu().tolist(), proc["scores"].detach().cpu().tolist()
                    if (raw_lbl := proc.get("labels")) is not None:
                        lbls = raw_lbl.detach().cpu().tolist() if torch.is_tensor(raw_lbl) else list(raw_lbl)
                        return [
                            {"query": queries[int(lb)], "score": float(sc), "box": [float(v) for v in bx]}
                            for bx, sc, lb in zip(boxes, scores, lbls)
                            if 0 <= int(lb) < len(queries)
                        ]
                    if (txt_lbl := proc.get("text_labels")) is not None:
                        return [
                            {"query": str(tl), "score": float(sc), "box": [float(v) for v in bx]}
                            for bx, sc, tl in zip(boxes, scores, list(txt_lbl))
                            if str(tl) in queries
                        ]
                except Exception:
                    pass

            probs, boxes_cxcywh = torch.sigmoid(outputs.logits[0]), outputs.pred_boxes[0]
            scale = float(max(h, w))
            scores_max, labels_idx = probs.max(dim=-1)
            dets: list[dict[str, Any]] = []
            for k_idx in torch.nonzero(scores_max >= self.score_threshold, as_tuple=False).reshape(-1).tolist():
                cx, cy, bw, bh = [float(x) * scale for x in boxes_cxcywh[k_idx].detach().cpu().tolist()]
                bx = [max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh), min(float(w), cx + 0.5 * bw), min(float(h), cy + 0.5 * bh)]
                dets.append({"query": queries[int(labels_idx[k_idx].item())], "score": float(scores_max[k_idx].item()), "box": bx})
            return dets

    def score_image(self, pil_img: Any, geneval_meta: dict[str, Any]) -> dict[str, Any]:
        """Verify all `include` / `exclude` / `color` / `position` GenEval clauses on `pil_img`."""
        tag = str(geneval_meta.get("tag", "unknown"))
        if not self.available:
            return {"available": False, "backend": self.backend, "tag": tag, "score": None}
        includes, excludes = list(geneval_meta.get("include") or []), list(geneval_meta.get("exclude") or [])
        queries: list[str] = []
        for clause in includes + excludes:
            cls_name = str(clause["class"]).strip()
            for q in [f"a photo of a {cls_name}"] + ([f"a photo of a {str(clause['color']).strip()} {cls_name}"] if clause.get("color") else []):
                if q not in queries:
                    queries.append(q)
        raw_dets = self.detect_queries(pil_img, queries)
        by_q = {q: _nms_boxes([d for d in raw_dets if d["query"] == q], iou_threshold=self.iou_threshold) for q in queries}

        matched: list[list[dict[str, Any]]] = []
        ok = True
        for clause in includes:
            cls_name, req_count = str(clause["class"]).strip(), int(clause.get("count", 1))
            base = list(by_q.get(f"a photo of a {cls_name}", []))
            if color := clause.get("color"):
                col_boxes = list(by_q.get(f"a photo of a {str(color).strip()} {cls_name}", []))
                cands = _nms_boxes(col_boxes + [b for b in base if _crop_matches_color_rgb(pil_img, b["box"], str(color))], iou_threshold=self.iou_threshold)
            else:
                cands = base
            pos = clause.get("position")
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                rel_str, ref_idx = str(pos[0]), int(pos[1])
                ref_boxes = matched[ref_idx] if 0 <= ref_idx < len(matched) else []
                cands = [b for b in cands if any(_check_spatial_relation(rel_str, b["box"], rb["box"]) for rb in ref_boxes)] if ref_boxes else []
            matched.append(cands)
            if len(cands) < req_count:
                ok = False

        for exc in excludes:
            if len(by_q.get(f"a photo of a {str(exc['class']).strip()}", [])) >= int(exc.get("count", 1)):
                ok = False
        return {"available": True, "backend": self.backend, "tag": tag, "score": 1.0 if ok else 0.0}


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
        self._image_embed_fn, self._text_embed_fn = image_embed_fn, text_embed_fn
        self._processor = self._model = self._device = None
        self.backend = "unavailable_offline"
        if image_embed_fn is not None and text_embed_fn is not None:
            self.backend = "custom_clip"
            return
        resolved = resolve_evaluator_model_dir(
            model_dir, "MORPHSERVE_CLIP_DIR", DEFAULT_CLIP_REPO, allow_hf_download=allow_hf_download, staging_root=staging_root
        )
        if resolved is None:
            return
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            self._device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
            self._processor = CLIPProcessor.from_pretrained(str(resolved), local_files_only=True)
            self._model = CLIPModel.from_pretrained(str(resolved), local_files_only=True).to(self._device)
            self._model.eval()
            self.backend = "transformers_clip"
        except Exception:
            self._processor = self._model = None
            self.backend = "unavailable_offline"

    @property
    def available(self) -> bool:
        return (self._image_embed_fn is not None and self._text_embed_fn is not None) or (self._model is not None and self._processor is not None)

    def _l2_norm_np(self, vec: Any) -> Any:
        import numpy as np

        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        nrm = float(np.linalg.norm(arr))
        return arr / nrm if nrm > 1e-12 else arr

    def _run_clip_feat(self, *, images: Any = None, text: list[str] | None = None) -> Any:
        import torch

        with torch.inference_mode():
            kw = {"images": images, "return_tensors": "pt"} if images is not None else {"text": text, "padding": True, "truncation": True, "max_length": 77, "return_tensors": "pt"}
            inp = {k: (v.to(self._device) if torch.is_tensor(v) else v) for k, v in self._processor(**kw).items()}
            raw = self._model.get_image_features(**inp) if images is not None else self._model.get_text_features(**inp)
            attr = "image_embeds" if images is not None else "text_embeds"
            feat = raw if torch.is_tensor(raw) else getattr(raw, attr, getattr(raw, "pooler_output", raw[0]))
            return self._l2_norm_np(feat[0].detach().float().cpu().numpy())

    def embed_image(self, pil_img: Any) -> Any | None:
        if not self.available:
            return None
        rgb = pil_img.convert("RGB")
        return self._l2_norm_np(self._image_embed_fn(rgb)) if self._image_embed_fn is not None else self._run_clip_feat(images=rgb)

    def embed_text(self, prompt: str) -> Any | None:
        if not self.available:
            return None
        return self._l2_norm_np(self._text_embed_fn(prompt)) if self._text_embed_fn is not None else self._run_clip_feat(text=[prompt])

    def score_edit_turn(self, gen_img: Any, prompt: str, source_img: Any | None = None) -> dict[str, Any]:
        if not self.available:
            return {"available": False, "backend": self.backend, "clip_t_pct": None, "clip_i_pct": None}
        import numpy as np

        e_img, e_txt = self.embed_image(gen_img), self.embed_text(prompt)
        clip_i = round(max(0.0, float(np.dot(e_img, self.embed_image(source_img)))) * 100.0, 4) if source_img is not None else None
        return {"available": True, "backend": self.backend, "clip_t_pct": round(max(0.0, float(np.dot(e_img, e_txt))) * 100.0, 4), "clip_i_pct": clip_i}

    def pair_similarity_pct(self, img_a: Any, img_b: Any) -> float | None:
        if not self.available:
            return None
        import numpy as np

        return round(max(0.0, float(np.dot(self.embed_image(img_a), self.embed_image(img_b)))) * 100.0, 4)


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
                model_dir=self.owlv2_model_dir, allow_hf_download=self.allow_hf_download, staging_root=self.staging_root
            )
        return self.owlv2_scorer

    def _get_clip(self) -> ClipEditingScorer:
        if self.clip_scorer is None:
            self.clip_scorer = ClipEditingScorer(
                model_dir=self.clip_model_dir, allow_hf_download=self.allow_hf_download, staging_root=self.staging_root
            )
        return self.clip_scorer

    def verify_tier1_bit_exact(self, ref_img: Any, cand_img: Any) -> dict[str, Any]:
        sha_r, sha_c = pil_sha256(ref_img), pil_sha256(cand_img)
        return {"tier": "tier1_bit_exact", "pass": sha_r == sha_c, "sha256_ref": sha_r, "sha256_cand": sha_c}

    def verify_tier2_image_pair(self, path_ref: Path, path_cand: Path, *, chained_turn: bool = False) -> dict[str, Any]:
        m = image_pair_metrics(path_ref, path_cand)
        m["pass"] = bool(m["sha256_equal"] or float(m["ssim"]) >= (self.min_chained_ssim if chained_turn else self.min_tier2_ssim))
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
        owlv2, clip = self._get_owlv2(), self._get_clip()
        ref_by_id = {r["session_id"]: r for r in ref_outcomes}
        cand_by_id = {c["session_id"]: c for c in cand_outcomes}

        matched_sessions = ref_ok_sessions = cand_ok_sessions = cand_missing = 0
        ar_total = ar_exact = post_dit_ar_total = post_dit_ar_exact = 0
        mmvet_ref: list[float] = []
        mmvet_cand: list[float] = []
        img_metrics: list[dict[str, Any]] = []
        turn0_ssims: list[float] = []
        chained_ssims: list[float] = []
        co_creation_ssims: list[float] = []
        edit_turn_ssims: dict[int, list[float]] = {}
        gv_ref: list[float] = []
        gv_cand: list[float] = []
        gv_by_tag: dict[str, dict[str, list[float]]] = {}
        gv_pairs: list[dict[str, Any]] = []
        clip_t_ref_l: list[float] = []
        clip_t_cand_l: list[float] = []
        clip_i_ref_l: list[float] = []
        clip_i_cand_l: list[float] = []
        clip_pair_sims: list[float] = []

        for sess in sessions:
            sid = sess.session_id
            ro, co = ref_by_id.get(sid), cand_by_id.get(sid)
            ref_ok, cand_ok = bool(ro and ro.get("status") == "ok"), bool(co and co.get("status") == "ok")
            ref_ok_sessions += int(ref_ok)
            cand_ok_sessions += int(cand_ok)
            cand_missing += int(ref_ok and not cand_ok)
            if not (ref_ok and cand_ok):
                continue
            matched_sessions += 1

            dit_idxs = [int(t.turn_idx) for t in sess.turns if t.modality_plan != "ar_only"]
            first_dit = min(dit_idxs) if dit_idxs else None
            r_txts, c_txts = list(ro.get("ar_texts") or []), list(co.get("ar_texts") or [])
            ar_turns = [t for t in sess.turns if t.modality_plan in ("ar_only", "cot_then_dit")]
            for idx in range(max(len(r_txts), len(c_txts))):
                rt = r_txts[idx] if idx < len(r_txts) else None
                ct = c_txts[idx] if idx < len(c_txts) else None
                ar_t = ar_turns[idx] if idx < len(ar_turns) else None
                is_post = bool(ar_t is not None and (bool(getattr(ar_t, "use_prev_image", False)) or (first_dit is not None and int(ar_t.turn_idx) > first_dit)))
                ar_total += 1
                matched_txt = (rt is not None) and (ct is not None) and (rt == ct)
                ar_exact += int(matched_txt)
                if is_post:
                    post_dit_ar_total += 1
                    post_dit_ar_exact += int(matched_txt)
                if ar_t is not None and ar_t.expected_answer and rt is not None and ct is not None:
                    mmvet_ref.append(score_mmvet_answer(rt, ar_t.expected_answer))
                    mmvet_cand.append(score_mmvet_answer(ct, ar_t.expected_answer))

            dit_turns = [t for t in sess.turns if t.modality_plan != "ar_only"]
            src_pil = None
            if eff_bench_root is not None and sess.turns and sess.turns[0].image_paths:
                src_p = eff_bench_root / sess.turns[0].image_paths[0]
                if src_p.is_file():
                    with Image.open(src_p) as raw_src:
                        src_pil = raw_src.convert("RGB")
                        src_pil.load()

            prev_ref_pil = None
            for img_idx, (rp_s, cp_s) in enumerate(zip(ro.get("image_paths_out") or [], co.get("image_paths_out") or [])):
                rp, cp = Path(rp_s), Path(cp_s)
                if not (rp.is_file() and cp.is_file()):
                    continue
                d_turn = dit_turns[img_idx] if img_idx < len(dit_turns) else None
                chained = bool(img_idx > 0 or (d_turn is not None and (d_turn.modality_plan == "cot_then_dit" or int(d_turn.turn_idx) > 0 or bool(getattr(d_turn, "use_prev_image", False)))))
                pair_m = self.verify_tier2_image_pair(rp, cp, chained_turn=chained)
                img_metrics.append(pair_m)
                if str(getattr(sess, "source_dataset", "")) == "geneval" and img_idx == 0:
                    gv_pairs.append({**{k: v for k, v in pair_m.items() if k != "pass"}, "session_id": sid})
                (chained_ssims if chained else turn0_ssims).append(float(pair_m["ssim"]))
                if str(getattr(sess, "quadrant", "")) == "interleaved_co_creation":
                    co_creation_ssims.append(float(pair_m["ssim"]))
                if d_turn is not None and d_turn.modality_plan == "dit_edit":
                    edit_turn_ssims.setdefault(int(d_turn.turn_idx), []).append(float(pair_m["ssim"]))

                if (
                    (d_turn is not None and d_turn.geneval_meta and owlv2.available)
                    or (d_turn is not None and d_turn.modality_plan == "dit_edit" and clip.available)
                    or (clip.available and img_idx + 1 < len(dit_turns))
                ):
                    with Image.open(rp) as rim, Image.open(cp) as cim:
                        r_rgb, c_rgb = rim.convert("RGB"), cim.convert("RGB")
                        r_rgb.load()
                        c_rgb.load()
                    if d_turn is not None and d_turn.geneval_meta and owlv2.available:
                        gr, gc_res = owlv2.score_image(r_rgb, d_turn.geneval_meta), owlv2.score_image(c_rgb, d_turn.geneval_meta)
                        if gr["score"] is not None and gc_res["score"] is not None:
                            gv_ref.append(float(gr["score"]))
                            gv_cand.append(float(gc_res["score"]))
                            slot = gv_by_tag.setdefault(str(gr["tag"]), {"ref": [], "cand": []})
                            slot["ref"].append(float(gr["score"]))
                            slot["cand"].append(float(gc_res["score"]))
                    if d_turn is not None and d_turn.modality_plan == "dit_edit" and clip.available:
                        eff_src = src_pil if src_pil is not None else prev_ref_pil
                        cr, cc = clip.score_edit_turn(r_rgb, d_turn.prompt, source_img=eff_src), clip.score_edit_turn(c_rgb, d_turn.prompt, source_img=eff_src)
                        if cr["clip_t_pct"] is not None and cc["clip_t_pct"] is not None:
                            clip_t_ref_l.append(float(cr["clip_t_pct"]))
                            clip_t_cand_l.append(float(cc["clip_t_pct"]))
                        if cr["clip_i_pct"] is not None and cc["clip_i_pct"] is not None:
                            clip_i_ref_l.append(float(cr["clip_i_pct"]))
                            clip_i_cand_l.append(float(cc["clip_i_pct"]))
                        if (ps := clip.pair_similarity_pct(r_rgb, c_rgb)) is not None:
                            clip_pair_sims.append(ps)
                    prev_ref_pil = r_rgb

        def _mean_or(vals: list[float], default: float | None = 1.0, digits: int = 6) -> float | None:
            return round(sum(vals) / len(vals), digits) if vals else default

        exact_pct = round(100.0 * ar_exact / max(1, ar_total), 2) if ar_total > 0 else 100.0
        post_dit_pct = round(100.0 * post_dit_ar_exact / max(1, post_dit_ar_total), 2) if post_dit_ar_total > 0 else 100.0
        ssims = [float(m["ssim"]) for m in img_metrics]
        mean_ssim, min_ssim = float(_mean_or(ssims, 1.0)), round(min(ssims, default=1.0), 6)
        sha_exact_n = sum(1 for m in img_metrics if m.get("sha256_equal"))
        min_t0, mean_t0 = round(min(turn0_ssims, default=1.0), 6), float(_mean_or(turn0_ssims, 1.0))
        min_ch, mean_ch = round(min(chained_ssims, default=1.0), 6), float(_mean_or(chained_ssims, 1.0))
        ref_mm = round(100.0 * sum(mmvet_ref) / len(mmvet_ref), 2) if mmvet_ref else 0.0
        cand_mm = round(100.0 * sum(mmvet_cand) / len(mmvet_cand), 2) if mmvet_cand else 0.0
        delta_mm = round(cand_mm - ref_mm, 2)
        ref_gv = round(100.0 * sum(gv_ref) / len(gv_ref), 2) if gv_ref else None
        cand_gv = round(100.0 * sum(gv_cand) / len(gv_cand), 2) if gv_cand else None
        delta_gv = round(cand_gv - ref_gv, 2) if (ref_gv is not None and cand_gv is not None) else None
        ct_r, ct_c = _mean_or(clip_t_ref_l, None, 3), _mean_or(clip_t_cand_l, None, 3)
        ci_r, ci_c = _mean_or(clip_i_ref_l, None, 3), _mean_or(clip_i_cand_l, None, 3)
        ct_d = round(ct_c - ct_r, 3) if (ct_r is not None and ct_c is not None) else None
        ci_d = round(ci_c - ci_r, 3) if (ci_r is not None and ci_c is not None) else None

        ssim_ok = (
            (min_ssim >= 1.0 - 1e-6 and mean_ssim >= 1.0 - 1e-6)
            if strict_ssim_1
            else (mean_t0 >= self.min_tier2_ssim and min_t0 >= min(self.min_tier2_ssim, 0.985) and mean_ch >= self.min_chained_ssim and min_ch >= min(self.min_chained_ssim, 0.90))
        )
        return {
            "matched_sessions": matched_sessions, "ref_ok_sessions": ref_ok_sessions,
            "cand_ok_sessions": cand_ok_sessions, "cand_missing_or_failed_sessions": cand_missing,
            "strict_ssim_1_gate": bool(strict_ssim_1),
            "ar_turns_compared": ar_total, "ar_greedy_exact_match_pct": exact_pct,
            "post_dit_ar_turns_compared": post_dit_ar_total, "post_dit_ar_exact_match_pct": post_dit_pct,
            "images_compared": len(img_metrics), "image_sha256_exact_count": sha_exact_n,
            "image_sha256_exact_pct": round(100.0 * sha_exact_n / max(1, len(img_metrics)), 2) if img_metrics else 100.0,
            "image_mean_ssim": mean_ssim, "image_min_ssim": min_ssim,
            "turn0_mean_ssim": mean_t0, "turn0_min_ssim": min_t0,
            "chained_multiturn_mean_ssim": mean_ch, "chained_multiturn_min_ssim": min_ch,
            "co_creation_images_compared": len(co_creation_ssims),
            "co_creation_mean_ssim": float(_mean_or(co_creation_ssims, 1.0)),
            "co_creation_min_ssim": round(min(co_creation_ssims, default=1.0), 6),
            "edit_per_turn_mean_ssim": {f"turn_{ti}": round(sum(v) / len(v), 6) for ti, v in sorted(edit_turn_ssims.items())},
            "mmvet_ref_score_pct": ref_mm, "mmvet_morphserve_score_pct": cand_mm, "mmvet_delta_pct": delta_mm,
            "owlv2_backend": owlv2.backend, "geneval_evaluated": len(gv_ref),
            "geneval_ref_score_pct": ref_gv, "geneval_morphserve_score_pct": cand_gv, "geneval_delta_pct": delta_gv,
            "geneval_by_tag": {
                tg: {"count": len(v["ref"]), "ref_pct": round(100.0 * sum(v["ref"]) / max(1, len(v["ref"])), 2),
                     "morphserve_pct": round(100.0 * sum(v["cand"]) / max(1, len(v["cand"])), 2)}
                for tg, v in sorted(gv_by_tag.items())
            },
            "geneval_sessions": len(gv_pairs),
            "geneval_sha256_exact_count": sum(1 for m in gv_pairs if m.get("sha256_equal")),
            "geneval_pairs": gv_pairs,
            "clip_backend": clip.backend, "edit_turns_evaluated": len(clip_t_ref_l),
            "clip_t_ref_pct": ct_r, "clip_t_morphserve_pct": ct_c, "clip_t_delta_pct": ct_d,
            "clip_i_ref_pct": ci_r, "clip_i_morphserve_pct": ci_c, "clip_i_delta_pct": ci_d,
            "clip_pair_mean_sim_pct": _mean_or(clip_pair_sims, None, 3),
            "lossless_pass": bool(
                ((matched_sessions > 0) or (len(sessions) == 0))
                and cand_missing == 0 and exact_pct == 100.0 and post_dit_pct == 100.0
                and ssim_ok and abs(delta_mm) <= 0.2
                and (delta_gv is None or (cand_gv >= ref_gv - 2.5))
                and (ct_d is None or abs(ct_d) <= 0.5)
            ),
        }


__all__ = [
    "ClipEditingScorer", "DEFAULT_CLIP_REPO", "DEFAULT_OWLV2_REPO", "ExactnessEvaluator", "MIB",
    "OwlV2GenEvalScorer", "compute_ssim_rgb", "gpu_mem_info_mib", "image_pair_metrics", "percentile",
    "pil_sha256", "read_shmem_kib", "resolve_evaluator_model_dir", "score_mmvet_answer", "tensor_sha256",
]
