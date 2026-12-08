"""Vendored `InternVL-U` runtime compatibility shims, checkpoint loader, and expert partition builders."""

from __future__ import annotations

import gc
import inspect
import math
from pathlib import Path
import sys
import types
from typing import Any, Callable

from morphserve.vmm import AllocatorScopeController, CudaGpuDeviceProbe, VaeScopePolicy
from morphserve.vmm.pager import (
    ALIGN_BYTES,
    MIB,
    ExpertPartitionSpec,
    LayerPackPlan,
    ParamSlice,
    align_up,
    pack_named_params,
)

INTERNVLU_VAE_SCOPE_POLICY = VaeScopePolicy(force_always_scope=True)


def _install_runtime_compat_shims(vendor_dir: Path | None = None) -> None:
    """Install lightweight compatibility shims for offline container execution (`timm`, `transformers>=5`)."""
    if vendor_dir is not None and vendor_dir.is_dir():
        v_str = str(vendor_dir)
        if v_str not in sys.path:
            sys.path.insert(0, v_str)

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

        timm_mod, layers_mod = types.ModuleType("timm"), types.ModuleType("timm.layers")
        layers_mod.DropPath = DropPath
        timm_mod.layers = layers_mod
        sys.modules.setdefault("timm", timm_mod)
        sys.modules.setdefault("timm.layers", layers_mod)

    import transformers.image_utils as iu
    from transformers.modeling_utils import PreTrainedModel
    import transformers.processing_utils as pu
    import transformers.utils as tu

    for obj, attr, val in (
        (PreTrainedModel, "all_tied_weights_keys", {}),
        (iu, "concatenate_list", lambda items: [x for sub in items for x in (sub if isinstance(sub, list) else [sub])]),
        (iu, "make_list_of_images", iu.make_flat_list_of_images),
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
            {"InternVLImagesKwargs": getattr(pu, "ImagesKwargs", dict), "InternVLProcessorKwargs": getattr(pu, "ProcessingKwargs", dict)},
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


def _drop_module_params_to_empty_device(mod: Any, dev: Any) -> None:
    import torch

    for p in mod.parameters():
        p.data = torch.empty(0, dtype=p.dtype, device=dev)
    for b in mod.buffers():
        b.data = b.data.to(dev)


def load_internvlu_pipeline(
    model_dir: Path,
    vendor_dir: Path | None = None,
    device_index: int = 0,
    *,
    defer_decoder_gpu: bool = False,
    defer_vlm_gpu: bool = False,
    drop_vlm_on_load: bool = False,
    drop_vae_on_load: bool = False,
) -> Any:
    """Load `InternVLUPipeline` avoiding redundant GPU weight spikes when paging or fissioning."""
    import torch

    if vendor_dir is None:
        repo_vendor = Path(__file__).resolve().parents[3] / "data/internvlu_pkg"
        if repo_vendor.is_dir():
            vendor_dir = repo_vendor

    _install_runtime_compat_shims(vendor_dir=vendor_dir)
    from diffusers.models import AutoencoderKLQwenImage
    from diffusers.schedulers import DPMSolverMultistepScheduler
    from internvlu import InternVLUPipeline
    from internvlu.diffusion import InternVLUGenerationDecoder
    from internvlu.processing_internvlu import InternVLUProcessor
    from internvlu.vlm import InternVLUChatModel
    from internvlu.vlm.modeling_intern_vit import InternVisionModel

    for cls_m in (InternVLUChatModel, InternVisionModel, InternVLUGenerationDecoder):
        if not getattr(cls_m, "_ms_post_init_patched", False):
            def _make_patched_init(fn: Any):
                def _patched_init(self: Any, *a: Any, **kw: Any) -> None:
                    fn(self, *a, **kw)
                    if "all_tied_weights_keys" not in self.__dict__:
                        self.all_tied_weights_keys = {}

                return _patched_init

            cls_m.__init__ = _make_patched_init(cls_m.__init__)
            cls_m._ms_post_init_patched = True

    if not getattr(InternVLUProcessor, "_ms_proc_patched", False):
        from internvlu.vlm.constants import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN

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
            self.image_seq_length = image_seq_length
            self.start_image_token, self.end_image_token, self.image_token = IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN
            self.image_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN) if tokenizer is not None else None
            self.blank_messages = blank_messages or {
                "text_blank_message": "Generate an image based on reference images.",
                "pure_blank_message": "Here is a random image <img_uncond>:",
            }
            self.image_processor, self.image_gen_processor, self.tokenizer = image_processor, image_gen_processor, tokenizer
            self.video_processor, self.chat_template, self.template_name = video_processor, chat_template, "qwen2_5-chat-v3"

        def _patched_merge_kwargs(self: Any, processing_kwargs_cls: Any = None, tokenizer_init_kwargs: Any = None, **kwargs: Any) -> dict[str, Any]:
            if getattr(self, "tokenizer", None) is not None:
                self.tokenizer.padding_side = kwargs.get("padding_side", "left")
            text_kw = {k: v for k, v in kwargs.items() if k in ("padding", "truncation", "max_length", "return_tensors", "add_special_tokens")}
            img_kw: dict[str, Any] = {"crop_to_patches": False}
            if "return_tensors" in kwargs:
                img_kw["return_tensors"] = kwargs["return_tensors"]
            return {"text_kwargs": text_kw, "images_kwargs": img_kw, "videos_kwargs": {}}

        InternVLUProcessor.__init__ = _patched_proc_init
        InternVLUProcessor._merge_kwargs = _patched_merge_kwargs
        InternVLUProcessor._ms_proc_patched = True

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

    pipe = InternVLUPipeline(vlm=vlm, generation_decoder=generation_decoder, vae=vae, scheduler=scheduler, processor=processor)

    for mod, drop, defer in (
        (pipe.vlm, drop_vlm_on_load, defer_vlm_gpu),
        (pipe.vae, drop_vae_on_load, False),
        (pipe.generation_decoder, False, defer_decoder_gpu),
    ):
        if drop:
            _drop_module_params_to_empty_device(mod, dev)
        elif defer:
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
                        [1.0 / torch.pow(mod.theta, torch.arange(0, dim, 2, device=dev, dtype=torch.float32).div(dim)) for dim in mod.axes_dim],
                        dim=0,
                    ).float()
        root_mod.eval()

    gc.collect()
    if torch.cuda.is_available():
        AllocatorScopeController(probe=CudaGpuDeviceProbe(device_index=device_index)).release_torch_cache(
            "load_internvlu_pipeline", record_hwm=False
        )
    return pipe


def build_internvlu_decoder_partition(
    pipeline: Any,
    super_handle_mib: int = 64,
    wrap_vae: bool = True,
    install_module_hooks: bool = True,
    vae_encode_restore: str = "none",
    vae_output_cloner: Callable[[Any], Any] | None = None,
) -> ExpertPartitionSpec:
    """Build declarative `ExpertPartitionSpec` for the `InternVL-U` generation decoder blocks + VAE."""
    decoder = pipeline.generation_decoder
    dec_inner = getattr(decoder, "decoder", decoder)
    blocks_seq = getattr(dec_inner, "transformer_blocks", None) or getattr(dec_inner, "blocks", None)
    hook_blocks = list(blocks_seq) if blocks_seq is not None and len(blocks_seq) > 0 else []
    num_layers = len(hook_blocks) if hook_blocks else 20

    buckets: list[list[tuple[str, Any]]] = [[] for _ in range(num_layers)]
    named_fn = getattr(decoder, "named_parameters", None)
    for pname, param in (named_fn() if callable(named_fn) else ()):
        lid = 0
        for marker in ("transformer_blocks.", "blocks.", "layers."):
            if marker in pname:
                tok = pname.split(marker, 1)[1].split(".", 1)[0]
                if tok.isdigit():
                    lid = min(num_layers - 1, int(tok))
                break
        buckets[lid].append((pname, param))

    plans: list[LayerPackPlan] = []
    max_used = 4096
    for lid in range(num_layers):
        entries, offset = pack_named_params(buckets[lid])
        used = max(offset, 4096)
        max_used = max(max_used, used)
        plans.append(LayerPackPlan(layer_idx=lid, used_bytes=used, params=entries))
    super_b = int(super_handle_mib) * MIB
    return ExpertPartitionSpec(
        name="internvlu_decoder",
        plans=plans,
        layer_stride_bytes=max(super_b, int(math.ceil(max_used / super_b)) * super_b),
        hook_modules=hook_blocks,
        vae_module=pipeline.vae if wrap_vae else None,
        install_module_hooks=install_module_hooks,
        vae_encode_restore=vae_encode_restore,
        vae_output_cloner=vae_output_cloner,
        vae_scope_policy=INTERNVLU_VAE_SCOPE_POLICY,
    )


def _build_internvlu_vlm_topological(vlm: Any, *, super_bytes: int) -> ExpertPartitionSpec:
    """Pack `InternVL-U` VLM in strict topological execution order with tight per-bucket strides."""
    def _round_super(nbytes: int) -> int:
        return max(super_bytes, int(math.ceil(max(4096, nbytes) / super_bytes)) * super_bytes)

    def _collect_unique(mod: Any, prefix: str, seen: set[int]) -> list[tuple[str, Any, int, int]]:
        out: list[tuple[str, Any, int, int]] = []
        np_fn = getattr(mod, "named_parameters", None) if mod is not None else None
        if not callable(np_fn):
            return out
        for pname, param in np_fn():
            if id(param) in seen:
                continue
            seen.add(id(param))
            nb = int(param.numel() * param.element_size())
            out.append((f"{prefix}.{pname}" if prefix else str(pname), param, nb, align_up(max(nb, 1), ALIGN_BYTES)))
        return out

    def _pack_entries(items: list[tuple[str, Any, int, int]]) -> tuple[list[ParamSlice], int]:
        off, slices = 0, []
        for pname, param, nb, aligned_nb in items:
            slices.append(ParamSlice(name=pname, offset=off, nbytes=nb, shape=tuple(int(d) for d in param.shape), dtype_str=str(param.dtype), param_ref=param))
            off += aligned_nb
        return slices, max(off, 4096)

    lm_root = getattr(vlm, "language_model", None) or vlm
    lm_inner = getattr(lm_root, "model", None) or lm_root
    embed_mod = getattr(lm_inner, "embed_tokens", None) or getattr(lm_inner, "tok_embeddings", None)
    layers_seq = getattr(lm_inner, "layers", None)
    layer_mods = list(layers_seq) if layers_seq is not None and len(layers_seq) > 0 else []
    norm_mod = getattr(lm_inner, "norm", None)
    lm_head_mod = getattr(lm_root, "lm_head", None) or getattr(vlm, "lm_head", None)

    seen_ids: set[int] = set()
    embed_items = _collect_unique(embed_mod, "embed_tokens", seen_ids)
    layer_item_groups = [_collect_unique(lmod, f"layers.{i}", seen_ids) for i, lmod in enumerate(layer_mods)]
    head_items = _collect_unique(norm_mod, "norm", seen_ids) + _collect_unique(lm_head_mod, "lm_head", seen_ids)
    stage0_items = _collect_unique(vlm, "", seen_ids)

    plans: list[LayerPackPlan] = []
    hook_modules: list[Any] = []
    hook_layer_indices: list[int] = []

    if stage0_items or (not embed_items and not layer_item_groups and not head_items):
        s0_slices, s0_used = _pack_entries(stage0_items)
        plans.append(LayerPackPlan(layer_idx=len(plans), used_bytes=s0_used, params=s0_slices, stride_bytes=_round_super(s0_used)))

    if embed_items:
        emb_slices, emb_used = _pack_entries(embed_items)
        b_idx = len(plans)
        plans.append(LayerPackPlan(layer_idx=b_idx, used_bytes=emb_used, params=emb_slices, stride_bytes=_round_super(emb_used)))
        if embed_mod is not None:
            hook_modules.append(embed_mod)
            hook_layer_indices.append(b_idx)

    target_layer_bin_bytes = max(super_bytes, 2 * super_bytes)
    cur_items: list[tuple[str, Any, int, int]] = []
    cur_bytes = 0
    cur_mods: list[Any] = []

    def _flush_layer_bin() -> None:
        nonlocal cur_items, cur_bytes, cur_mods
        if not cur_items:
            return
        sl, used = _pack_entries(cur_items)
        b_idx = len(plans)
        plans.append(LayerPackPlan(layer_idx=b_idx, used_bytes=used, params=sl, stride_bytes=_round_super(used)))
        for m in cur_mods:
            hook_modules.append(m)
            hook_layer_indices.append(b_idx)
        cur_items, cur_bytes, cur_mods = [], 0, []

    for lmod, items in zip(layer_mods, layer_item_groups):
        if not items:
            continue
        l_bytes = sum(it[3] for it in items)
        if cur_items and (cur_bytes + l_bytes) > target_layer_bin_bytes:
            _flush_layer_bin()
        cur_items.extend(items)
        cur_bytes += l_bytes
        cur_mods.append(lmod)
    _flush_layer_bin()

    if head_items:
        h_slices, h_used = _pack_entries(head_items)
        b_idx = len(plans)
        plans.append(LayerPackPlan(layer_idx=b_idx, used_bytes=h_used, params=h_slices, stride_bytes=_round_super(h_used)))
        for hm in (norm_mod, lm_head_mod):
            if hm is not None:
                hook_modules.append(hm)
                hook_layer_indices.append(b_idx)

    max_stride = max((p.stride_bytes for p in plans), default=super_bytes)
    return ExpertPartitionSpec(
        name="internvlu_vlm_topological",
        plans=plans,
        layer_stride_bytes=max_stride,
        hook_modules=hook_modules,
        vae_module=None,
        extra_hook_methods=(),
        install_module_hooks=bool(hook_modules),
        vae_encode_restore="none",
        hook_layer_indices=hook_layer_indices,
    )


def build_internvlu_vlm_partition(
    pipeline: Any,
    super_handle_mib: int = 16,
    install_module_hooks: bool = False,
    *,
    topological_variable_stride: bool = False,
) -> ExpertPartitionSpec:
    """Build FFD (default) or Innovation 5A topological variable-stride bins for `InternVL-U` VLM co-paging."""
    vlm = pipeline.vlm
    super_b = max(2 * MIB, int(super_handle_mib) * MIB)
    if topological_variable_stride:
        return _build_internvlu_vlm_topological(vlm, super_bytes=super_b)

    seen_ids: set[int] = set()
    unique_params: list[tuple[int, str, Any, int, int]] = []
    named_fn = getattr(vlm, "named_parameters", None)
    for idx, (pname, param) in enumerate(named_fn() if callable(named_fn) else ()):
        if id(param) not in seen_ids:
            seen_ids.add(id(param))
            nb = int(param.numel() * param.element_size())
            unique_params.append((idx, pname, param, nb, align_up(max(nb, 1), ALIGN_BYTES)))

    target_min = max(max((x[4] for x in unique_params), default=4096), 256 * MIB)
    stride_b = max(super_b, int(math.ceil(target_min / super_b)) * super_b)

    bin_offsets: list[int] = []
    bin_entries: list[list[ParamSlice]] = []
    for _, pname, param, nb, aligned_nb in sorted(unique_params, key=lambda x: (-x[4], x[0])):
        b_idx = next((i for i, off in enumerate(bin_offsets) if off + aligned_nb <= stride_b), -1)
        if b_idx < 0:
            b_idx = len(bin_offsets)
            bin_offsets.append(0)
            bin_entries.append([])
        bin_entries[b_idx].append(ParamSlice(name=pname, offset=bin_offsets[b_idx], nbytes=nb, shape=tuple(int(d) for d in param.shape), dtype_str=str(param.dtype), param_ref=param))
        bin_offsets[b_idx] += aligned_nb

    plans = (
        [LayerPackPlan(layer_idx=i, used_bytes=max(bin_offsets[i], 4096), params=bin_entries[i], stride_bytes=stride_b) for i in range(len(bin_offsets))]
        if bin_offsets
        else [LayerPackPlan(layer_idx=0, used_bytes=4096, params=[], stride_bytes=stride_b)]
    )
    return ExpertPartitionSpec(
        name="internvlu_vlm",
        plans=plans,
        layer_stride_bytes=stride_b,
        hook_modules=[],
        install_module_hooks=install_module_hooks,
    )


__all__ = [
    "INTERNVLU_VAE_SCOPE_POLICY",
    "build_internvlu_decoder_partition",
    "build_internvlu_vlm_partition",
    "load_internvlu_pipeline",
]
