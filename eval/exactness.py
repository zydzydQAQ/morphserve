"""Tiered Exactness verification (`SHA256`, `SSIM`, `PSNR`, `MAE_u8`) & MMVet / GenEval scoring."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
from pathlib import Path
import re
from typing import Any

_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
}
_STOPWORDS = frozenset(
    {"a", "an", "the", "is", "are", "was", "were", "be", "in", "on", "at", "to", "of", "for", "by", "with", "and", "or"}
)
_NUM_WORD_RE = re.compile(r"\b(" + "|".join(_NUM_WORDS) + r")\b", flags=re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)(?![A-Za-z0-9_]|\.\d)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_STRONG_CUE_RE = re.compile(
    r"\b(?:final\s+)?(?:answer|total|result|sum|count)\b\s*(?:is|are|=|:)\s*[*_`\"'(\[]*\s*(-?\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def pil_sha256(pil_img: Any) -> str:
    """Bit-exact SHA256 digest of contiguous RGB uint8 pixel bytes."""
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(np.asarray(pil_img.convert("RGB"), dtype=np.uint8)).tobytes()).hexdigest()


def tensor_sha256(tensor: Any) -> str:
    """Bit-exact SHA256 digest of raw tensor bytes."""
    import torch

    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def compute_ssim_rgb(img_a: Any, img_b: Any) -> dict[str, Any]:
    """8x8 windowed RGB SSIM, PSNR (dB), MAE (`uint8`), and max abs pixel diff."""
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
        ab = a[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, c).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        bb = b[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, c).transpose(0, 2, 4, 1, 3).reshape(-1, 64)
        mu_a, mu_b = ab.mean(axis=1), bb.mean(axis=1)
        var_a, var_b = ab.var(axis=1), bb.var(axis=1)
        cov = ((ab - mu_a[:, None]) * (bb - mu_b[:, None])).mean(axis=1)
        ssim = float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))).mean())
    return {
        "ssim": round(float(ssim), 6),
        "psnr_db": round(psnr, 2),
        "mae_u8": round(float(diff.mean()), 4),
        "max_abs_diff_u8": int(diff.max()),
    }


def image_pair_metrics(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two image files against Crossfade's Tiered Exactness Red Line."""
    from PIL import Image

    with Image.open(path_a) as ia, Image.open(path_b) as ib:
        sha_a, sha_b, qual = pil_sha256(ia), pil_sha256(ib), compute_ssim_rgb(ia, ib)
    return {
        "sha256_equal": sha_a == sha_b,
        **qual,
        "sha256_a": sha_a[:16],
        "sha256_b": sha_b[:16],
    }


def is_degenerate_output(text: str) -> bool:
    """Detect degenerate repetitive LLM collapse (char runs or low-entropy token loops)."""
    cleaned = re.sub(r"<\|(?:im_start|im_end|endoftext)\|>", " ", text or "").strip()
    if not cleaned:
        return False
    if re.search(r"([A-Za-z0-9])\1{15,}", cleaned):
        return True
    toks = cleaned.split()
    if len(toks) >= 40 and (len(set(toks)) / float(len(toks))) < 0.15:
        return True
    return False


def extract_final_number(prediction: str) -> str | None:
    """Extract conclusive final numeric answer from `prediction`."""
    if not prediction or is_degenerate_output(prediction):
        return None
    txt = _NUM_WORD_RE.sub(lambda m: _NUM_WORDS[m.group(0).lower()], prediction.replace("−", "-"))
    txt = re.sub(r"(?<=\d),(?=\d)", "", txt)
    for pat in (_BOXED_RE, _STRONG_CUE_RE, _NUM_TOKEN_RE):
        matches = list(pat.finditer(txt))
        if matches:
            cand = matches[-1].group(1).strip()
            nums = list(_NUM_TOKEN_RE.finditer(cand))
            if nums:
                return nums[-1].group(1)
    return None


def score_mmvet_answer(prediction: str, reference: str) -> float:
    """Lexical / numeric equivalence scorer for MMVet QA items."""
    if not reference or not prediction or is_degenerate_output(prediction):
        return 0.0
    ref_norm = _NUM_WORD_RE.sub(lambda m: _NUM_WORDS[m.group(0).lower()], reference.strip().lower())
    if re.fullmatch(r"-?\d+(?:\.\d+)?", ref_norm):
        pred_num = extract_final_number(prediction)
        if pred_num is None:
            return 0.0
        try:
            return 1.0 if abs(float(pred_num) - float(ref_norm)) <= 1e-6 else 0.0
        except ValueError:
            return 0.0
    ref_toks = {t for t in re.findall(r"[a-z0-9]+", ref_norm) if t not in _STOPWORDS}
    pred_toks = {t for t in re.findall(r"[a-z0-9]+", prediction.lower()) if t not in _STOPWORDS}
    if not ref_toks:
        return 0.0
    overlap = sum(1 for t in ref_toks if t in pred_toks or f"{t}s" in pred_toks or (t.endswith("s") and t[:-1] in pred_toks))
    return round(overlap / float(len(ref_toks)), 4)


def evaluate_image_batch(ref_paths: Sequence[Path], cand_paths: Sequence[Path]) -> dict[str, Any]:
    """Summarize Tiered Exactness across paired reference and candidate image outputs."""
    pairs = [image_pair_metrics(a, b) for a, b in zip(ref_paths, cand_paths)]
    if not pairs:
        return {"count": 0, "bit_exact_pct": 0.0, "min_ssim": 0.0, "max_mae_u8": 0.0, "pass": False}
    bit_exact = sum(1 for p in pairs if p["sha256_equal"])
    min_ssim = min(float(p["ssim"]) for p in pairs)
    max_mae = max(float(p["mae_u8"]) for p in pairs)
    return {
        "count": len(pairs),
        "bit_exact_pct": round(100.0 * bit_exact / float(len(pairs)), 2),
        "min_ssim": round(min_ssim, 6),
        "max_mae_u8": round(max_mae, 4),
        "pass": min_ssim >= 0.99 and max_mae <= 2.0,
    }
