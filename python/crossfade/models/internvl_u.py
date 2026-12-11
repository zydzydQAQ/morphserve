"""Deep `InternVLUBackend` (`bridge_mllm_dit`) directly implementing `ModelBackend`.

Unifies offline `timm`/`transformers>=5` compat shims, full `InternVLUPipeline` checkpoint loading,
20-block DiT `ExpertPager` (unwrapping `generation_decoder.decoder.transformer_blocks`) + 12 GiB VLM
co-paging (`build_internvlu_vlm_partition`), 16B-aligned compact bridge serialization (~0.44 MiB),
real `image_pipeline` + `latents_to_pixels` Scoped-VAE decoding, and `scheduler.step()` + DiT-block
preemption hooks.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import inspect
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import types
from typing import Any

from ..config import MIB, ClusterConfig
from ..runtime.memory import HbmBudgetManager, ModelMemoryProfile, VaeScopePolicy, auto_super_handle_mib
from ..runtime.preempt import PreemptionController
from ..runtime.vmm import (
    ALIGN_BYTES,
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    LayerPackPlan,
    NumaMirror,
    ParamSlice,
    TriPoolVmm,
    align_up,
)

INTERNVLU_DIT_BLOCKS = 20


def _resolve_vendor_dir(model_dir: Path, vendor_dir: Path | None) -> Path | None:
    candidates: list[Path] = []
    if vendor_dir is not None:
        candidates.append(Path(vendor_dir))
    env_v = os.environ.get("INTERNVLU_VENDOR_DIR", "").strip()
    if env_v:
        candidates.append(Path(env_v))
    candidates.extend([
        model_dir.parent.parent / "vendor" / "internvlu_pkg",
        Path(__file__).resolve().parents[3] / "data" / "internvlu_pkg",
    ])
    for cand in candidates:
        if cand.is_dir():
            return cand
    return vendor_dir


def install_internvlu_compat_shims(vendor_dir: Path | None = None) -> None:
    """Install lightweight compatibility shims for offline `timm` and `transformers>=5`."""
    if vendor_dir is not None and vendor_dir.is_dir() and str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))

    try:
        import timm.layers  # noqa: F401
    except ImportError:
        import torch.nn as nn

        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True) -> None:
                super().__init__()
                self.drop_prob, self.scale_by_keep = float(drop_prob), bool(scale_by_keep)

            def forward(self, x: Any) -> Any:
                if self.drop_prob == 0.0 or not self.training:
                    return x
                keep = 1.0 - self.drop_prob
                rnd = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
                if keep > 0.0 and self.scale_by_keep:
                    rnd.div_(keep)
                return x * rnd

        t_mod, l_mod = types.ModuleType("timm"), types.ModuleType("timm.layers")
        l_mod.DropPath = DropPath
        t_mod.layers = l_mod
        sys.modules.setdefault("timm", t_mod)
        sys.modules.setdefault("timm.layers", l_mod)

    try:
        import transformers.image_utils as iu
        from transformers.modeling_utils import PreTrainedModel
        import transformers.processing_utils as pu
        import transformers.utils as tu

        for obj, attr, val in (
            (PreTrainedModel, "all_tied_weights_keys", {}),
            (iu, "concatenate_list", lambda items: [x for sub in items for x in (sub if isinstance(sub, list) else [sub])]),
            (iu, "make_list_of_images", getattr(iu, "make_flat_list_of_images", lambda imgs: imgs)),
            (iu, "is_valid_image", lambda img: img is not None),
            (iu, "valid_images", lambda imgs: True),
            (iu, "validate_preprocess_arguments", lambda *a, **kw: None),
            (tu, "is_flash_attn_greater_or_equal_2_10", lambda: False),
        ):
            if not hasattr(obj, attr):
                setattr(obj, attr, val)

        for mod_name, attrs in (
            (
                "transformers.models.internvl.processing_internvl",
                {
                    "InternVLImagesKwargs": getattr(pu, "ImagesKwargs", dict),
                    "InternVLProcessorKwargs": getattr(pu, "ProcessingKwargs", dict),
                },
            ),
            (
                "transformers.models.internvl.video_processing_internvl",
                {"InternVLVideoProcessor": type("InternVLVideoProcessor", (), {})},
            ),
        ):
            try:
                mod = __import__(mod_name, fromlist=["_"])
            except ImportError:
                mod = types.ModuleType(mod_name)
                sys.modules[mod_name] = mod
            for k, v in attrs.items():
                if not hasattr(mod, k):
                    setattr(mod, k, v)
    except ImportError:
        pass


def load_internvlu_pipeline(
    model_dir: Path,
    vendor_dir: Path | None = None,
    device_index: int = 0,
    *,
    defer_decoder_gpu: bool = False,
    defer_vlm_gpu: bool = False,
) -> Any:
    """Load real `InternVLUPipeline` with offline compat patches and optional CPU-deferred paging weights."""
    import torch

    eff_vendor = _resolve_vendor_dir(Path(model_dir), vendor_dir)
    install_internvlu_compat_shims(vendor_dir=eff_vendor)

    from diffusers.models import AutoencoderKLQwenImage  # type: ignore
    from diffusers.schedulers import DPMSolverMultistepScheduler  # type: ignore
    from internvlu import InternVLUPipeline  # type: ignore
    from internvlu.diffusion import InternVLUGenerationDecoder  # type: ignore
    from internvlu.processing_internvlu import InternVLUProcessor  # type: ignore
    from internvlu.vlm import InternVLUChatModel  # type: ignore
    from internvlu.vlm.modeling_intern_vit import InternVisionModel  # type: ignore

    for cls_m in (InternVLUChatModel, InternVisionModel, InternVLUGenerationDecoder):
        if not getattr(cls_m, "_cf_post_init_patched", False):

            def _make_patched_init(fn: Any):
                def _patched_init(self: Any, *a: Any, **kw: Any) -> None:
                    fn(self, *a, **kw)
                    if "all_tied_weights_keys" not in self.__dict__:
                        self.all_tied_weights_keys = {}

                return _patched_init

            cls_m.__init__ = _make_patched_init(cls_m.__init__)
            cls_m._cf_post_init_patched = True

    if not getattr(InternVLUProcessor, "_cf_proc_patched", False):
        from internvlu.vlm.constants import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN  # type: ignore

        def _patched_proc_init(
            self: Any,
            image_processor: Any = None,
            image_gen_processor: Any = None,
            tokenizer: Any = None,
            video_processor: Any = None,
            image_seq_length: int = 256,
            chat_template: str | None = None,
            blank_messages: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            del kwargs
            self.image_seq_length = image_seq_length
            self.start_image_token, self.end_image_token, self.image_token = (
                IMG_START_TOKEN,
                IMG_END_TOKEN,
                IMG_CONTEXT_TOKEN,
            )
            self.image_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN) if tokenizer is not None else None
            self.blank_messages = blank_messages or {
                "text_blank_message": "Generate an image based on reference images.",
                "pure_blank_message": "Here is a random image <img_uncond>:",
            }
            self.image_processor = image_processor
            self.image_gen_processor = image_gen_processor
            self.tokenizer = tokenizer
            self.video_processor = video_processor
            self.chat_template = chat_template
            self.template_name = "qwen2_5-chat-v3"

        def _patched_merge_kwargs(
            self: Any, processing_kwargs_cls: Any = None, tokenizer_init_kwargs: Any = None, **kwargs: Any
        ) -> dict[str, Any]:
            del processing_kwargs_cls, tokenizer_init_kwargs
            if getattr(self, "tokenizer", None) is not None:
                self.tokenizer.padding_side = kwargs.get("padding_side", "left")
            text_kw = {
                k: v
                for k, v in kwargs.items()
                if k in ("padding", "truncation", "max_length", "return_tensors", "add_special_tokens")
            }
            img_kw: dict[str, Any] = {"crop_to_patches": False}
            if "return_tensors" in kwargs:
                img_kw["return_tensors"] = kwargs["return_tensors"]
            return {"text_kwargs": text_kw, "images_kwargs": img_kw, "videos_kwargs": {}}

        InternVLUProcessor.__init__ = _patched_proc_init
        InternVLUProcessor._merge_kwargs = _patched_merge_kwargs
        InternVLUProcessor._cf_proc_patched = True

    if torch.cuda.is_available():
        torch.cuda.set_device(device_index)
    dev = torch.device(f"cuda:{device_index}") if torch.cuda.is_available() else torch.device("cpu")

    def _load_bf16(cls_obj: Any, sub_path: Path) -> Any:
        try:
            mod = cls_obj.from_pretrained(str(sub_path), dtype=torch.bfloat16, low_cpu_mem_usage=False, local_files_only=True)
        except TypeError:
            mod = cls_obj.from_pretrained(str(sub_path), torch_dtype=torch.bfloat16, low_cpu_mem_usage=False, local_files_only=True)
        for p in mod.parameters():
            if p.is_floating_point() and p.dtype != torch.bfloat16:
                p.data = p.data.to(dtype=torch.bfloat16)
        for bname, b in mod.named_buffers():
            if b.is_floating_point() and b.dtype != torch.bfloat16 and "freq" not in bname.lower():
                b.data = b.data.to(dtype=torch.bfloat16)
        return mod

    vlm = _load_bf16(InternVLUChatModel, model_dir / "vlm")
    generation_decoder = _load_bf16(InternVLUGenerationDecoder, model_dir / "generation_decoder")
    vae = _load_bf16(AutoencoderKLQwenImage, model_dir / "vae")
    scheduler = DPMSolverMultistepScheduler.from_pretrained(str(model_dir / "scheduler"), local_files_only=True)

    class _MutableConfigDict(dict):
        def __getattr__(self, name: str) -> Any:
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name: str, value: Any) -> None:
            self[name] = value

    scheduler._internal_dict = _MutableConfigDict(dict(scheduler.config))
    processor = InternVLUProcessor.from_pretrained(str(model_dir / "processor"), local_files_only=True)

    lm = getattr(vlm, "language_model", None)
    if lm is not None and hasattr(lm, "forward"):
        orig_lm_fwd = lm.forward
        if "padding_type" not in inspect.signature(orig_lm_fwd).parameters:

            def _safe_lm_fwd(*a: Any, **kw: Any) -> Any:
                kw.pop("padding_type", None)
                return orig_lm_fwd(*a, **kw)

            lm.forward = _safe_lm_fwd
        if getattr(lm, "generation_config", None) is not None and lm.generation_config.pad_token_id is None:
            lm.generation_config.pad_token_id = processor.tokenizer.eos_token_id

    pipe = InternVLUPipeline(
        vlm=vlm, generation_decoder=generation_decoder, vae=vae, scheduler=scheduler, processor=processor
    )
    for mod, defer in (
        (pipe.vlm, defer_vlm_gpu),
        (pipe.vae, False),
        (pipe.generation_decoder, defer_decoder_gpu),
    ):
        if defer:
            for b in mod.buffers():
                b.data = b.data.to(dev)
        else:
            mod.to(dev)

    # Materialize non-persistent plain tensor attributes (e.g. UnifiedMSRoPE.all_inv_freqs).
    for root_mod in (pipe.vlm, pipe.generation_decoder, pipe.vae):
        for mod in root_mod.modules():
            if hasattr(mod, "all_inv_freqs") and hasattr(mod, "axes_dim") and hasattr(mod, "theta"):
                inv_f = getattr(mod, "all_inv_freqs", None)
                if inv_f is None or getattr(inv_f, "is_meta", False) or inv_f.device != dev:
                    mod.all_inv_freqs = torch.cat(
                        [
                            1.0 / torch.pow(mod.theta, torch.arange(0, dim, 2, device=dev, dtype=torch.float32).div(dim))
                            for dim in mod.axes_dim
                        ],
                        dim=0,
                    ).float()
        root_mod.eval()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pipe


def clone_diffusers_output(obj: Any) -> Any:
    """Clone tensors inside diffusers `BaseOutput` / `DiagonalGaussianDistribution` out of Arena 2."""
    import torch

    if torch.is_tensor(obj):
        return obj.clone()
    if hasattr(obj, "latent_dist"):
        for attr in ("parameters", "mean", "logvar", "std", "var"):
            val = getattr(obj.latent_dist, attr, None)
            if torch.is_tensor(val):
                setattr(obj.latent_dist, attr, val.clone())
        return obj
    for attr in ("sample", "latents"):
        if hasattr(obj, attr) and torch.is_tensor(getattr(obj, attr)):
            setattr(obj, attr, getattr(obj, attr).clone())
            return obj
    if isinstance(obj, tuple):
        return tuple(clone_diffusers_output(x) for x in obj)
    if isinstance(obj, list):
        return [clone_diffusers_output(x) for x in obj]
    if isinstance(obj, dict):
        return {k: clone_diffusers_output(v) for k, v in obj.items()}
    return obj


def pack_bridge_state(bridge_inputs: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Pack InternVL-U compact bridge conditioning tensors into 16B-aligned contiguous bytes (~0.44 MiB)."""
    import torch

    chunks: list[bytes] = []
    offset = 0

    def _rec(val: Any) -> Any:
        nonlocal offset
        if val is None:
            return {"k": "none"}
        if torch.is_tensor(val):
            pad = (-offset) & 15
            if pad:
                chunks.append(b"\x00" * pad)
                offset += pad
            raw_b = val.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
            node = {
                "k": "tensor",
                "dtype": str(val.dtype).removeprefix("torch."),
                "shape": list(val.shape),
                "off": offset,
                "len": len(raw_b),
            }
            chunks.append(raw_b)
            offset += len(raw_b)
            return node
        if isinstance(val, list):
            return {"k": "list", "v": [_rec(x) for x in val]}
        return {"k": "const", "v": val}

    tree = {k: _rec(v) for k, v in bridge_inputs.items()}
    blob = b"".join(chunks)
    return blob, {"total_bytes": len(blob), "logical_bytes": len(blob), "tree": tree}


def unpack_bridge_state(raw: bytes, meta: dict[str, Any], *, device: Any = "cpu") -> dict[str, Any]:
    """Reconstruct InternVL-U `bridge_inputs` dictionary from packed bytes + tree metadata."""
    import torch

    mv = memoryview(raw)

    def _rec(node: Any) -> Any:
        kind = node.get("k")
        if kind == "none":
            return None
        if kind == "const":
            return node["v"]
        if kind == "list":
            return [_rec(x) for x in node["v"]]
        dt = getattr(torch, str(node["dtype"]))
        if int(node["len"]) == 0:
            return torch.empty(node["shape"], dtype=dt, device=device)
        u8 = torch.frombuffer(bytearray(mv[node["off"] : node["off"] + node["len"]]), dtype=torch.uint8)
        return u8.view(dt).reshape(node["shape"]).to(device)

    return {k: _rec(v) for k, v in (meta.get("tree") or {}).items()}


def _pack_named_param_list(items: list[tuple[str, Any]]) -> tuple[list[ParamSlice], int]:
    off = 0
    slices: list[ParamSlice] = []
    for pname, param in items:
        nb = int(param.numel()) * int(param.element_size())
        slices.append(ParamSlice(pname, off, nb, tuple(int(d) for d in param.shape), str(param.dtype), param))
        off = align_up(off + nb, ALIGN_BYTES)
    return slices, max(off, 4096)


def _collect_internvlu_dit_buckets(pipeline: Any) -> tuple[list[Any], list[list[tuple[str, Any]]]]:
    dec = getattr(pipeline, "generation_decoder", None)
    dec_inner = getattr(dec, "decoder", dec) if dec is not None else None
    raw_blocks = (
        getattr(dec_inner, "transformer_blocks", None) or getattr(dec_inner, "blocks", None)
        if dec_inner is not None
        else None
    )
    hook_blocks = list(raw_blocks) if (raw_blocks is not None and len(raw_blocks) > 0) else []
    num_layers = len(hook_blocks) if hook_blocks else INTERNVLU_DIT_BLOCKS

    buckets: list[list[tuple[str, Any]]] = [[] for _ in range(num_layers)]
    named_fn = getattr(dec, "named_parameters", None) if dec is not None else None
    if callable(named_fn):
        for pname, param in named_fn():
            lid = 0
            for marker in ("transformer_blocks.", "blocks.", "layers."):
                if marker in pname:
                    tok = pname.split(marker, 1)[1].split(".", 1)[0]
                    if tok.isdigit():
                        lid = min(num_layers - 1, int(tok))
                    break
            buckets[lid].append((pname, param))
    elif hook_blocks:
        for bidx, blk in enumerate(hook_blocks):
            if callable(getattr(blk, "named_parameters", None)):
                for pname, param in blk.named_parameters():
                    buckets[bidx].append((f"transformer_blocks.{bidx}.{pname}", param))
    return hook_blocks, buckets


def _resolve_internvlu_super_handle_mib(pipeline: Any, configured_mib: int) -> int:
    """Honor explicit `super_handle_mib > 0`; otherwise derive from DiT block raw bytes."""
    if int(configured_mib) > 0:
        return int(configured_mib)
    _, buckets = _collect_internvlu_dit_buckets(pipeline)
    raw_sizes = [
        sum(int(p.numel()) * int(p.element_size()) for _, p in bucket)
        for bucket in buckets
        if bucket
    ]
    return auto_super_handle_mib(raw_sizes)


def build_internvlu_dit_partition(pipeline: Any, *, super_handle_mib: int = 0) -> ExpertPartitionSpec:
    """Partition the 20 InternVL-U DiT transformer blocks (unwrapping `generation_decoder.decoder`)."""
    eff_super_mib = _resolve_internvlu_super_handle_mib(pipeline, super_handle_mib)
    hook_blocks, buckets = _collect_internvlu_dit_buckets(pipeline)
    num_layers = len(buckets)

    plans: list[LayerPackPlan] = []
    max_used = 4096
    for lid in range(num_layers):
        entries, used = _pack_named_param_list(buckets[lid])
        max_used = max(max_used, used)
        plans.append(LayerPackPlan(layer_idx=lid, used_bytes=used, params=entries))
    super_b = max(2 * MIB, int(eff_super_mib) * MIB)
    stride_b = max(super_b, int(math.ceil(max_used / super_b)) * super_b)
    return ExpertPartitionSpec(
        name="internvlu_dit",
        plans=plans,
        layer_stride_bytes=stride_b,
        hook_modules=hook_blocks,
    )


def build_internvlu_vlm_partition(
    pipeline: Any,
    *,
    super_handle_mib: int = 16,
) -> ExpertPartitionSpec:
    """Build topological variable-stride VLM parameter partition for quota co-paging."""
    vlm = getattr(pipeline, "vlm", None)
    super_b = max(2 * MIB, int(super_handle_mib) * MIB)

    def _round_super(nbytes: int) -> int:
        return max(super_b, int(math.ceil(max(4096, nbytes) / super_b)) * super_b)

    def _collect_unique(mod: Any, prefix: str, seen: set[int]) -> list[tuple[str, Any, int, int]]:
        out: list[tuple[str, Any, int, int]] = []
        np_fn = getattr(mod, "named_parameters", None) if mod is not None else None
        if not callable(np_fn):
            return out
        for pname, param in np_fn():
            if id(param) in seen:
                continue
            seen.add(id(param))
            nb = int(param.numel()) * int(param.element_size())
            out.append((f"{prefix}.{pname}" if prefix else str(pname), param, nb, align_up(max(nb, 1), ALIGN_BYTES)))
        return out

    def _pack_tuples(items: list[tuple[str, Any, int, int]]) -> tuple[list[ParamSlice], int]:
        off = 0
        slices: list[ParamSlice] = []
        for pname, param, nb, aligned_nb in items:
            slices.append(ParamSlice(pname, off, nb, tuple(int(d) for d in param.shape), str(param.dtype), param))
            off += aligned_nb
        return slices, max(off, 4096)

    if vlm is None:
        return ExpertPartitionSpec(
            name="internvlu_vlm_topological",
            plans=[LayerPackPlan(0, 4096, [], stride_bytes=super_b)],
            layer_stride_bytes=super_b,
            install_module_hooks=False,
        )

    lm_root = getattr(vlm, "language_model", None) or vlm
    lm_inner = getattr(lm_root, "model", None) or lm_root
    embed_mod = getattr(lm_inner, "embed_tokens", None) or getattr(lm_inner, "tok_embeddings", None)
    layers_seq = getattr(lm_inner, "layers", None)
    layer_mods = list(layers_seq) if (layers_seq is not None and len(layers_seq) > 0) else []
    norm_mod = getattr(lm_inner, "norm", None)
    lm_head_mod = getattr(lm_root, "lm_head", None) or getattr(vlm, "lm_head", None)

    seen_ids: set[int] = set()
    embed_items = _collect_unique(embed_mod, "embed_tokens", seen_ids)
    layer_groups = [_collect_unique(lm, f"layers.{i}", seen_ids) for i, lm in enumerate(layer_mods)]
    head_items = _collect_unique(norm_mod, "norm", seen_ids) + _collect_unique(lm_head_mod, "lm_head", seen_ids)
    stage0_items = _collect_unique(vlm, "", seen_ids)

    plans: list[LayerPackPlan] = []
    hook_modules: list[Any] = []
    hook_indices: list[int] = []

    if stage0_items or (not embed_items and not layer_groups and not head_items):
        sl, used = _pack_tuples(stage0_items)
        plans.append(LayerPackPlan(len(plans), used, sl, stride_bytes=_round_super(used)))

    if embed_items:
        sl, used = _pack_tuples(embed_items)
        bi = len(plans)
        plans.append(LayerPackPlan(bi, used, sl, stride_bytes=_round_super(used)))
        if embed_mod is not None:
            hook_modules.append(embed_mod)
            hook_indices.append(bi)

    target_bin = 2 * super_b
    cur_items: list[tuple[str, Any, int, int]] = []
    cur_bytes = 0
    cur_mods: list[Any] = []

    def _flush() -> None:
        nonlocal cur_items, cur_bytes, cur_mods
        if not cur_items:
            return
        sl, used = _pack_tuples(cur_items)
        bi = len(plans)
        plans.append(LayerPackPlan(bi, used, sl, stride_bytes=_round_super(used)))
        for m in cur_mods:
            hook_modules.append(m)
            hook_indices.append(bi)
        cur_items, cur_bytes, cur_mods = [], 0, []

    for lmod, grp in zip(layer_mods, layer_groups):
        if not grp:
            continue
        lb = sum(it[3] for it in grp)
        if cur_items and (cur_bytes + lb) > target_bin:
            _flush()
        cur_items.extend(grp)
        cur_bytes += lb
        cur_mods.append(lmod)
    _flush()

    if head_items:
        sl, used = _pack_tuples(head_items)
        bi = len(plans)
        plans.append(LayerPackPlan(bi, used, sl, stride_bytes=_round_super(used)))
        for hm in (norm_mod, lm_head_mod):
            if hm is not None:
                hook_modules.append(hm)
                hook_indices.append(bi)

    max_stride = max((p.stride_bytes for p in plans), default=super_b)
    return ExpertPartitionSpec(
        name="internvlu_vlm_topological",
        plans=plans,
        layer_stride_bytes=max_stride,
        hook_modules=hook_modules,
        hook_layer_indices=hook_indices,
        install_module_hooks=bool(hook_modules),
    )


def _is_real_internvlu_pipeline(pipeline: Any) -> bool:
    return bool(
        hasattr(pipeline, "image_pipeline")
        and hasattr(pipeline, "processor")
        and hasattr(pipeline, "vlm")
        and callable(getattr(pipeline, "_prepare_diffusion_inputs", None))
    )


def _format_prompt_with_history(prompt: str, history: list[tuple[str, str]], *, max_turns: int = 6) -> str:
    if not history:
        return prompt
    lines: list[str] = []
    for old_q, old_a in history[-max(1, int(max_turns)) :]:
        if str(old_q).strip():
            lines.append(f"User: {str(old_q).strip()}")
        if str(old_a).strip():
            lines.append(f"Assistant: {str(old_a).strip()}")
    if not lines:
        return prompt
    lines.append(f"User: {str(prompt).strip()}")
    return "\n".join(lines)


def _tensor_or_pil_to_rgb_pil(obj: Any) -> Any:
    from PIL import Image
    import torch

    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, (list, tuple)) and obj:
        return _tensor_or_pil_to_rgb_pil(obj[0])
    if torch.is_tensor(obj):
        t = obj.detach()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] in (1, 3, 4):
            t = t[:3].permute(1, 2, 0)
        t = t.float()
        if float(t.min().item()) < -0.05:
            t = t * 0.5 + 0.5
        if float(t.max().item()) <= 1.5:
            t = t.clamp(0.0, 1.0) * 255.0
        else:
            t = t.clamp(0.0, 255.0)
        return Image.fromarray(t.to(torch.uint8).contiguous().cpu().numpy()).convert("RGB")
    return None


@dataclass
class _InternVLUSession:
    history: list[tuple[str, str]] = field(default_factory=list)
    bridge_inputs: dict[str, Any] = field(default_factory=dict)
    bridge_bytes: int = 0
    last_pil_image: Any = None
    last_image_path: str = ""


class InternVLUBackend:
    """Direct `ModelBackend` implementation for InternVL-U (`bridge_mllm_dit`)."""

    def __init__(
        self,
        *,
        rank: int,
        config: ClusterConfig,
        model_dir: Path,
        vendor_dir: Path | None = None,
        device_index: int = 0,
        numa_node: int = 0,
        pipeline: Any | None = None,
    ) -> None:
        self.rank = int(rank)
        self.config = config
        self.model_dir = Path(model_dir)
        self.vendor_dir = _resolve_vendor_dir(self.model_dir, vendor_dir)
        self.device_index = int(device_index)
        self.numa_node = int(numa_node)
        self._quota_constrained = bool(
            config.vmm.gpu_memory_quota_mib is not None and float(config.vmm.gpu_memory_quota_mib) > 0.0
        )
        self._copage_vlm = bool(config.vmm.use_vmm and config.vmm.use_expert_pager and self._quota_constrained)

        install_internvlu_compat_shims(vendor_dir=self.vendor_dir)
        self.pipeline = (
            pipeline
            if pipeline is not None
            else load_internvlu_pipeline(
                self.model_dir,
                vendor_dir=self.vendor_dir,
                device_index=self.device_index,
                defer_decoder_gpu=bool(config.vmm.use_expert_pager),
                defer_vlm_gpu=bool(self._copage_vlm),
            )
        )
        self._is_real_pipeline = _is_real_internvlu_pipeline(self.pipeline)
        self._super_handle_mib = _resolve_internvlu_super_handle_mib(self.pipeline, config.vmm.super_handle_mib)
        self.dit_partition = build_internvlu_dit_partition(self.pipeline, super_handle_mib=self._super_handle_mib)
        self.pager = ExpertPager(self.dit_partition, numa_node=self.numa_node)

        self.vlm_partition: ExpertPartitionSpec | None = None
        self.vlm_pager: ExpertPager | None = None
        if self._copage_vlm and getattr(self.pipeline, "vlm", None) is not None:
            self.vlm_partition = build_internvlu_vlm_partition(self.pipeline, super_handle_mib=self._super_handle_mib)
            self.vlm_pager = ExpertPager(self.vlm_partition, numa_node=self.numa_node)

        self.vmm: TriPoolVmm | None = None
        self.budget: HbmBudgetManager | None = None
        self.preempt: PreemptionController | None = None
        self._pacer: H2dLock | None = None
        self._lock = threading.RLock()
        self._sessions: dict[str, _InternVLUSession] = {}
        self._hooks: list[Any] = []

    def _vlm_num_layers(self) -> int:
        vlm = getattr(self.pipeline, "vlm", None)
        lm = getattr(vlm, "language_model", vlm)
        cfg = getattr(lm, "config", None)
        n = int(getattr(cfg, "num_hidden_layers", 0) or 0)
        if n > 0:
            return n
        layers = getattr(getattr(lm, "model", lm), "layers", None)
        if layers is not None and len(layers) > 0:
            return len(layers)
        return self.num_dit_layers()

    def memory_profile(self) -> ModelMemoryProfile:
        # When co-paging VLM and DiT under a tight quota, they are mutually exclusive on GPU so the
        # simultaneous Arena-3 pool only needs max(DiT, VLM), while `total_mirror_bytes()` holds their sum.
        vmm_super_demand = (
            max(self.dit_partition.total_mirror_bytes, self.vlm_partition.total_mirror_bytes)
            if self.vlm_partition is not None
            else self.dit_partition.total_mirror_bytes
        )
        return ModelMemoryProfile(
            model_family="internvl_u",
            cuda_nccl_reserve_mib=0.0,
            default_ar_demand_bytes=2 * self._vlm_num_layers() * 2 * MIB,
            vmm_kv_demand_bytes=0,
            vmm_super_demand_bytes=vmm_super_demand,
            preferred_super_handle_mib=self._super_handle_mib,
            vae_scope_policy=VaeScopePolicy(force_always_scope=True),
            clone_output_fn=clone_diffusers_output,
        )

    def num_dit_layers(self) -> int:
        return self.dit_partition.num_layers or INTERNVLU_DIT_BLOCKS

    def total_mirror_bytes(self) -> int:
        return self.dit_partition.total_mirror_bytes + (
            self.vlm_partition.total_mirror_bytes if self.vlm_partition is not None else 0
        )

    def gen_expert_bytes(self) -> int:
        return self.dit_partition.total_mirror_bytes

    def resident_alpha(self) -> float:
        return self.pager.resident_alpha()

    def supports_stream_transfer(self) -> bool:
        return False  # Compact ~0.44 MiB bridge uses single-shot NCCL.

    def attach_expert_mirror(
        self, mirror: NumaMirror | None, *, populate: bool, pacer: H2dLock | None = None
    ) -> None:
        if self.vmm is None or not self.config.vmm.use_expert_pager:
            return
        init_alpha = self.config.initial_alphas_map.get(self.rank, 1.0)
        eff_pacer = pacer if pacer is not None else self._pacer
        self.pager.bind(
            self.vmm,
            mirror=mirror,
            populate_mirror=populate,
            initial_alpha=init_alpha,
            pacer=eff_pacer,
            mirror_offset=0,
        )
        if self.vlm_pager is not None:
            vlm_off = self.dit_partition.total_mirror_bytes if mirror is not None else 0
            # Keep VLM warm from startup on hybrid/understanding ranks (`init_alpha < 0.5`)
            # while leaving DiT warm on gen ranks (`init_alpha >= 0.5`).
            vlm_init_alpha = (1.0 if init_alpha < 0.5 else 0.0) if self._copage_vlm else 1.0
            self.vlm_pager.bind(
                self.vmm,
                mirror=mirror,
                populate_mirror=populate,
                initial_alpha=vlm_init_alpha,
                pacer=eff_pacer,
                mirror_offset=vlm_off,
            )

    def sublayer_boundary_modules(self) -> list[Any]:
        """InternVL-U DiT blocks (~20.3 ms at 1024^2) satisfy layer-boundary feasibility without sublayer splits."""
        return []

    def bind_runtime(
        self,
        *,
        vmm: TriPoolVmm | None,
        budget: HbmBudgetManager,
        preempt: PreemptionController,
        pacer: H2dLock | None,
        defer_expert_bind: bool = False,
    ) -> None:
        self.vmm = vmm
        self.budget = budget
        self.preempt = preempt
        self._pacer = pacer
        budget.pager = self.pager
        if (not defer_expert_bind) and vmm is not None and self.config.vmm.use_expert_pager and self.pager.expert_id < 0:
            init_alpha = self.config.initial_alphas_map.get(self.rank, 1.0)
            # When decoder weights were deferred to CPU on load, we must materialize a host mirror during bind.
            self.pager.bind(vmm, populate_mirror=True, initial_alpha=init_alpha, pacer=pacer)
            if self.vlm_pager is not None and self.vlm_pager.expert_id < 0:
                vlm_init_alpha = 1.0 if init_alpha < 0.5 else 0.0
                self.vlm_pager.bind(vmm, populate_mirror=True, initial_alpha=vlm_init_alpha, pacer=pacer)

        # Register DiT block yield hooks only when VLM is not co-paged (avoids 20*steps no-op hooks under co-paging).
        if not self._copage_vlm:
            def _yield_hook(_m: Any, _inp: Any, _out: Any) -> None:
                if self.preempt is not None:
                    self.preempt.maybe_yield(step_boundary=False)

            for mod in self.dit_partition.hook_modules:
                if hasattr(mod, "register_forward_hook"):
                    self._hooks.append(mod.register_forward_hook(_yield_hook))

    def warmup(self) -> None:
        if not self._is_real_pipeline:
            return None
        try:
            import torch

            it = self.begin_ar_decode(ctx_id="__warmup__", prompt="Warmup.", max_tokens=1)
            try:
                it["step_fn"]()
            finally:
                rb = it.get("rollback_fn")
                if callable(rb):
                    rb()
                self.release_context("__warmup__")
            if torch.cuda.is_available():
                torch.cuda.synchronize(self._device())
        except Exception:
            pass

    def _device(self) -> Any:
        import torch

        return torch.device(f"cuda:{self.device_index}") if torch.cuda.is_available() else torch.device("cpu")

    def _get_session(self, ctx_id: str) -> _InternVLUSession:
        with self._lock:
            sess = self._sessions.get(ctx_id)
            if sess is None:
                sess = _InternVLUSession()
                self._sessions[ctx_id] = sess
            return sess

    def _load_pil_if_any(self, sess: _InternVLUSession, image_paths: tuple[str, ...], use_prev_image: bool) -> Any:
        if use_prev_image and sess.last_pil_image is not None:
            return sess.last_pil_image
        if image_paths:
            from PIL import Image

            with Image.open(image_paths[0]) as raw:
                im = raw.convert("RGB")
                im.load()
            sess.last_pil_image = im
            return im
        return None

    @contextmanager
    def _vlm_execution_scope(self, *, need_vision: bool = True):
        if self.vlm_pager is None or self.vmm is None or self.vlm_pager.expert_id < 0:
            yield
            return
        if self.pager.expert_id >= 0:
            self.vmm.expert_set_pinned(self.pager.expert_id, False)
        with self.vlm_pager.generation_mode(async_prefetch=True):
            if need_vision:
                self.vlm_pager.wait_layer_if_needed(0)
            yield

    def _prepare_real_bridge(
        self,
        sess: _InternVLUSession,
        prompt: str,
        *,
        pil_img: Any = None,
        height: int = 512,
        width: int = 512,
    ) -> dict[str, Any]:
        import torch

        dev = self._device()
        img_proc = self.pipeline.processor.image_gen_processor
        stride = int(img_proc.merge_size) * int(img_proc.patch_size)
        gh = max(stride, (int(height) // stride) * stride)
        gw = max(stride, (int(width) // stride) * stride)

        with torch.inference_mode():
            with self._vlm_execution_scope():
                inp = self.pipeline.processor(
                    prompt=prompt,
                    image=pil_img,
                    generation_mode="image",
                    padding=True,
                    return_tensors="pt",
                    height=gh,
                    width=gw,
                )
                inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
                v_out = self.pipeline.vlm.generate_hidden_states(
                    input_ids=inp["input_ids"],
                    attention_mask=inp["attention_mask"],
                    pixel_values=inp.get("pixel_values"),
                )
            diff_inp = self.pipeline._prepare_diffusion_inputs(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"),
                pixel_values_gen=inp.get("pixel_values_gen"),
                image_grid_thw_gen=inp.get("image_grid_thw_gen"),
                generation_flags=inp["generation_flags"],
                vlm_hidden_states=v_out.hidden_states,
            )
            del inp, v_out
        if getattr(dev, "type", "cpu") == "cuda":
            torch.cuda.current_stream(dev).synchronize()
        sess.bridge_inputs = dict(diff_inp)
        blob, _ = pack_bridge_state(sess.bridge_inputs)
        sess.bridge_bytes = len(blob)
        return sess.bridge_inputs

    def begin_ar_decode(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]:
        sess = self._get_session(ctx_id)

        if not self._is_real_pipeline:
            emitted = [0]

            def _mock_step() -> tuple[int, bool]:
                emitted[0] += 1
                return 200 + emitted[0], emitted[0] >= max(1, int(max_tokens))

            def _mock_finalize(toks: list[int]) -> dict[str, Any]:
                chat_fn = getattr(self.pipeline, "chat", None)
                text = (
                    str(chat_fn(prompt, max_new_tokens=max_tokens))
                    if callable(chat_fn)
                    else f"ivlu_r{self.rank}_toks{len(toks)}"
                )
                sess.history.append((prompt, text))
                if prepare_for_dit:
                    prep_fn = getattr(self.pipeline, "prepare_diffusion_inputs", None)
                    if callable(prep_fn):
                        sess.bridge_inputs = dict(prep_fn(prompt))
                        blob, _ = pack_bridge_state(sess.bridge_inputs)
                        sess.bridge_bytes = len(blob)
                    else:
                        sess.bridge_bytes = 450 * 1024
                est_kv = max(4096, len(prompt) * 9216)
                return {"text": text, "kv_bytes": est_kv, "bridge_bytes": sess.bridge_bytes}

            return {"step_fn": _mock_step, "finalize_fn": _mock_finalize}

        # Genuine per-token KV-cached AR decode over `vlm.language_model` (B=1).
        import torch

        dev = self._device()
        pil_img = self._load_pil_if_any(sess, image_paths, use_prev_image)
        eff_prompt = _format_prompt_with_history(prompt, sess.history)
        vlm = self.pipeline.vlm
        lm = getattr(vlm, "language_model", vlm)
        tok = getattr(self.pipeline, "tokenizer", None) or getattr(self.pipeline.processor, "tokenizer", None)
        max_tok = max(1, int(max_tokens))

        inputs = self.pipeline.processor(
            prompt=eff_prompt, image=pil_img, generation_mode="text", padding=True, return_tensors="pt"
        )
        input_ids = inputs["input_ids"].to(dev)
        attn_mask = inputs.get("attention_mask")
        if attn_mask is None:
            attn_mask = torch.ones_like(input_ids, dtype=torch.long, device=dev)
        else:
            attn_mask = attn_mask.to(dev)
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None and torch.is_tensor(pixel_values):
            pixel_values = pixel_values.to(dev)

        seq_len = int(input_ids.shape[1])
        full_mask = torch.ones((1, seq_len + max_tok), dtype=attn_mask.dtype, device=dev)
        full_mask[:, :seq_len] = attn_mask

        with torch.inference_mode(), self._vlm_execution_scope(need_vision=(pixel_values is not None)):
            inputs_embeds = lm.get_input_embeddings()(input_ids)
            if pixel_values is not None and callable(getattr(vlm, "extract_feature", None)):
                pv = pixel_values.to(dtype=inputs_embeds.dtype) if pixel_values.is_floating_point() else pixel_values
                vit_embeds = vlm.extract_feature(pv)
                img_ctx_id = getattr(vlm, "img_context_token_id", None)
                if img_ctx_id is None:
                    img_ctx_id = getattr(self.pipeline.processor, "image_token_id", None)
                if img_ctx_id is None and tok is not None and callable(getattr(tok, "convert_tokens_to_ids", None)):
                    img_ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
                if img_ctx_id is not None:
                    selected = input_ids.reshape(-1) == int(img_ctx_id)
                    n_sel = int(selected.sum().item())
                    if n_sel > 0:
                        flat_emb = inputs_embeds.reshape(-1, inputs_embeds.shape[-1]).clone()
                        flat_vit = vit_embeds.reshape(-1, inputs_embeds.shape[-1]).to(
                            device=flat_emb.device, dtype=flat_emb.dtype
                        )
                        take = min(n_sel, int(flat_vit.shape[0]))
                        if take == n_sel:
                            flat_emb[selected] = flat_vit[:take]
                        else:
                            sel_idx = torch.nonzero(selected, as_tuple=False).reshape(-1)[:take]
                            flat_emb[sel_idx] = flat_vit[:take]
                        inputs_embeds = flat_emb.reshape_as(inputs_embeds)

            if seq_len > 1:
                prefill_out = lm(
                    inputs_embeds=inputs_embeds[:, :-1],
                    attention_mask=full_mask[:, : seq_len - 1],
                    use_cache=True,
                    return_dict=True,
                )
                init_pkv = prefill_out.past_key_values
                first_embeds: Any = inputs_embeds[:, -1:]
            else:
                init_pkv = None
                first_embeds = inputs_embeds

        eos_ids: set[int] = set()
        for src in (
            getattr(getattr(lm, "generation_config", None), "eos_token_id", None),
            getattr(getattr(lm, "config", None), "eos_token_id", None),
            getattr(tok, "eos_token_id", None) if tok is not None else None,
        ):
            if isinstance(src, int):
                eos_ids.add(int(src))
            elif isinstance(src, (list, tuple, set)):
                eos_ids.update(int(x) for x in src if x is not None)

        state: dict[str, Any] = {
            "pkv": init_pkv,
            "first_embeds": first_embeds,
            "curr_id": None,
            "cur_len": seq_len,
            "emitted_ids": [],
        }

        def _real_step() -> tuple[int, bool]:
            with torch.inference_mode(), self._vlm_execution_scope(need_vision=False):
                cur_len = int(state["cur_len"])
                step_mask = full_mask[:, :cur_len]
                if state["first_embeds"] is not None:
                    out = lm(
                        inputs_embeds=state["first_embeds"],
                        attention_mask=step_mask,
                        past_key_values=state["pkv"],
                        use_cache=True,
                        return_dict=True,
                    )
                    state["first_embeds"] = None
                else:
                    out = lm(
                        input_ids=state["curr_id"],
                        attention_mask=step_mask,
                        past_key_values=state["pkv"],
                        use_cache=True,
                        return_dict=True,
                    )
                next_id_t = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                next_tok = int(next_id_t.item())
                state["pkv"] = out.past_key_values
                state["curr_id"] = next_id_t
                state["cur_len"] = cur_len + 1
                state["emitted_ids"].append(next_tok)
                done = len(state["emitted_ids"]) >= max_tok or (next_tok in eos_ids)
                return next_tok, done

        def _real_rollback() -> None:
            state["pkv"] = None
            state["first_embeds"] = None
            state["curr_id"] = None
            state["emitted_ids"].clear()

        def _real_finalize(tok_ids_out: list[int]) -> dict[str, Any]:
            emitted = list(state["emitted_ids"] or tok_ids_out)
            state["pkv"] = None
            state["first_embeds"] = None
            state["curr_id"] = None
            if tok is not None and callable(getattr(tok, "decode", None)):
                text = str(tok.decode(emitted, skip_special_tokens=True)).strip()
            else:
                text = " ".join(str(x) for x in emitted)
            sess.history.append((prompt, text))
            if prepare_for_dit:
                self._prepare_real_bridge(sess, prompt, pil_img=pil_img)

            lm_cfg = getattr(lm, "config", None)
            n_layers = int(getattr(lm_cfg, "num_hidden_layers", 0) or self._vlm_num_layers())
            n_heads = int(getattr(lm_cfg, "num_attention_heads", 0) or 1)
            n_kv_heads = int(getattr(lm_cfg, "num_key_value_heads", 0) or n_heads)
            hidden_sz = int(getattr(lm_cfg, "hidden_size", 0) or 0)
            head_dim = int(getattr(lm_cfg, "head_dim", 0) or (hidden_sz // max(1, n_heads) if hidden_sz > 0 else 128))
            bytes_per_tok = 2 * n_layers * n_kv_heads * head_dim * 2
            kv_bytes = max(4096, (seq_len + len(emitted)) * bytes_per_tok, sess.bridge_bytes)
            return {"text": text, "kv_bytes": kv_bytes, "bridge_bytes": sess.bridge_bytes}

        return {"step_fn": _real_step, "rollback_fn": _real_rollback, "finalize_fn": _real_finalize}

    def run_ar(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        it = self.begin_ar_decode(
            ctx_id=ctx_id,
            prompt=prompt,
            image_paths=image_paths,
            use_prev_image=use_prev_image,
            max_tokens=max_tokens,
            prepare_for_dit=prepare_for_dit,
        )
        toks, ts = [], []
        for _ in range(max(1, int(max_tokens))):
            tok, done = it["step_fn"]()
            toks.append(tok)
            ts.append(time.perf_counter())
            if done:
                break
        final = it["finalize_fn"](toks)
        ttft = round((ts[0] - t0) * 1000.0, 2) if ts else 0.0
        tpots = [round((ts[i] - ts[i - 1]) * 1000.0, 2) for i in range(1, len(ts))]
        return {"status": "ok", "ttft_ms": ttft, "tpots_ms": tpots, **final}

    @contextmanager
    def _scheduler_step_preempt_hook(self, *, hw_key: tuple[int, int]):
        sched_obj = getattr(getattr(self.pipeline, "image_pipeline", None), "scheduler", None)
        orig_step = getattr(sched_obj, "step", None) if sched_obj is not None else None
        if self.preempt is None or not self.preempt.config.enabled or not callable(orig_step):
            yield
            return

        preempt_cm = self.preempt.dit_session(hw_key=hw_key)

        def _wrapped_step(*args: Any, **kwargs: Any) -> Any:
            out = orig_step(*args, **kwargs)
            assert self.preempt is not None
            if self._copage_vlm and self.vmm is not None and self.pager.expert_id >= 0 and self.preempt.pending_ar_count() > 0:
                self.pager.suspend_generation_for_preemption(unpin_expert=True)
                try:
                    self.preempt.maybe_yield(step_boundary=True)
                finally:
                    if self.vlm_pager is not None and self.vlm_pager.expert_id >= 0:
                        self.vmm.expert_set_pinned(self.vlm_pager.expert_id, False)
                    self.pager.ensure_all_resident_sync()
                    self.vmm.expert_set_pinned(self.pager.expert_id, True)
            else:
                self.preempt.maybe_yield(step_boundary=True)
            return out

        sched_obj.step = _wrapped_step
        try:
            with preempt_cm:
                yield
        finally:
            sched_obj.step = orig_step

    def run_dit(
        self,
        *,
        ctx_id: str,
        prompt: str,
        height: int = 512,
        width: int = 512,
        dit_steps: int = 20,
        seed: int = 42,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        save_image_path: str = "",
    ) -> dict[str, Any]:
        sess = self._get_session(ctx_id)
        t0 = time.perf_counter()

        if not self._is_real_pipeline:
            with self.pager.generation_mode() as h2d_ms:
                gen_fn = getattr(self.pipeline, "generate_image", None)
                out = (
                    gen_fn(
                        prompt=prompt,
                        height=height,
                        width=width,
                        num_inference_steps=dit_steps,
                        diffusion_inputs=sess.bridge_inputs or None,
                    )
                    if callable(gen_fn)
                    else None
                )
            t_vae0 = time.perf_counter()
            if out is not None and self.budget is not None:
                out = self.budget.scoped_vae_call(lambda x: x, out, is_decode=True, height=height, width=width)
            vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
            if save_image_path and out is not None and hasattr(out, "save"):
                Path(save_image_path).parent.mkdir(parents=True, exist_ok=True)
                out.save(save_image_path)
                sess.last_image_path = save_image_path
            return {
                "status": "ok",
                "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "h2d_weight_ms": h2d_ms,
                "map_ms": float(self.pager.last_map_ms),
                "missing_frac": float(self.pager.last_missing_frac),
                "vae_ms": vae_ms,
                "kv_bytes": max(4096, sess.bridge_bytes),
                "image_path": sess.last_image_path,
            }

        import torch

        dev = self._device()
        is_cuda = getattr(dev, "type", "cpu") == "cuda"
        img_proc = self.pipeline.processor.image_gen_processor
        stride = int(img_proc.merge_size) * int(img_proc.patch_size)
        gh = max(stride, (int(height) // stride) * stride)
        gw = max(stride, (int(width) // stride) * stride)

        if not sess.bridge_inputs:
            pil_img = self._load_pil_if_any(sess, image_paths, use_prev_image)
            self._prepare_real_bridge(sess, prompt, pil_img=pil_img, height=gh, width=gw)

        if self.vlm_pager is not None and self.vmm is not None and self.vlm_pager.expert_id >= 0:
            self.vmm.expert_set_pinned(self.vlm_pager.expert_id, False)

        gen = torch.Generator(device=dev).manual_seed(int(seed))
        base_kwargs: dict[str, Any] = {
            **sess.bridge_inputs,
            "all_cfg_scale": 4.5,
            "part_cfg_scale": 2.0,
            "num_inference_steps": int(dit_steps),
            "num_images_per_prompt": 1,
            "use_resolution_binning": False,
            "height": gh,
            "width": gw,
            "generator": gen,
        }
        with torch.inference_mode():
            with self._scheduler_step_preempt_hook(hw_key=(gh, gw)):
                with self.pager.generation_mode(async_prefetch=True) as h2d_ms:
                    self.pager.wait_layer_if_needed(0)
                    latents_out = self.pipeline.image_pipeline(**base_kwargs, output_type="latent").images
            lat_bf16 = latents_out.to(torch.bfloat16)
            del latents_out

            t_vae0 = time.perf_counter()
            if self.budget is not None:
                imgs_t = self.budget.scoped_vae_call(
                    self.pipeline.image_pipeline.latents_to_pixels,
                    lat_bf16,
                    is_decode=True,
                    height=gh,
                    width=gw,
                )
            else:
                imgs_t = self.pipeline.image_pipeline.latents_to_pixels(lat_bf16)
            if is_cuda:
                torch.cuda.current_stream(dev).synchronize()
            vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
            del lat_bf16

        pil_img = _tensor_or_pil_to_rgb_pil(imgs_t)
        if pil_img is not None:
            sess.last_pil_image = pil_img
            if save_image_path:
                Path(save_image_path).parent.mkdir(parents=True, exist_ok=True)
                pil_img.save(save_image_path)
                sess.last_image_path = save_image_path

        return {
            "status": "ok",
            "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "h2d_weight_ms": round(float(h2d_ms), 2),
            "map_ms": float(self.pager.last_map_ms),
            "missing_frac": float(self.pager.last_missing_frac),
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, sess.bridge_bytes),
            "image_path": sess.last_image_path,
        }

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]:
        sess = self._get_session(ctx_id)
        if sess.bridge_inputs:
            raw, meta = pack_bridge_state(sess.bridge_inputs)
            meta["history"] = list(sess.history)
        else:
            raw = json.dumps({"history": sess.history}).encode("utf-8")
            meta = {"total_bytes": len(raw), "logical_bytes": len(raw), "json_only": True}
        if release_after_pack:
            self.release_context(ctx_id)
        return raw, meta

    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None:
        sess = self._get_session(new_ctx_id)
        if meta.get("json_only"):
            data = json.loads(raw.decode("utf-8")) if raw else {}
            sess.history = list(data.get("history") or ())
        else:
            sess.bridge_inputs = unpack_bridge_state(raw, meta, device=self._device())
            sess.bridge_bytes = len(raw)
            sess.history = list(meta.get("history") or ())

    def mark_thinking(self, ctx_id: str) -> None:
        del ctx_id

    def release_context(self, ctx_id: str) -> None:
        with self._lock:
            self._sessions.pop(ctx_id, None)

    def peak_reserved_mib(self) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_reserved(self.device_index) / MIB, 2)
        except Exception:
            pass
        return 0.0

    def close(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        with self._lock:
            self._sessions.clear()
        if self.vlm_pager is not None:
            self.vlm_pager.close()
        self.pager.close()
