"""Neutral stock upstream model loaders and executors for isolated baselines.

ZERO Crossfade optimizations live here:
- No `BagelExecutionInterceptor`, no `VmmKvCache`, no `TriPoolVmm`, no `ExpertPager`,
  no Scoped-VAE, no CoW CFG, no GPU loopback, no batch-invariant decode, no sub-step preemption.
- Applies ONLY the symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify & `post_layernorm`
  correctness fix and offline `InternVL-U` `timm`/`transformers>=5` compatibility shims.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import gc
import importlib.machinery
import inspect
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Any, Callable

MIB = 1024 * 1024


class StockNaiveCache:
    """Minimal vanilla `NaiveCache` compatible fallback for offline/unit-test environments."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.key_cache: dict[int, Any] = {l: None for l in range(self.num_layers)}
        self.value_cache: dict[int, Any] = {l: None for l in range(self.num_layers)}
        self.key_values_lens: list[int] | None = None

    @staticmethod
    def merge(caches: Any) -> Any:
        return list(caches)


def resolve_stock_naive_cache_cls() -> type:
    try:
        from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache  # type: ignore

        return NaiveCache
    except ImportError:
        return StockNaiveCache


def resolve_stock_sampling_params_cls() -> type:
    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams  # type: ignore

        return OmniDiffusionSamplingParams
    except ImportError:

        class _FallbackSamplingParams:
            def __init__(self, **kwargs: Any) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, v)

        return _FallbackSamplingParams


def apply_symmetric_vit_fix(pipeline: Any) -> None:
    """Symmetric upstream `vllm-omni 0.30.0` ViT `nhwpqc` patchify & `post_layernorm` crash fix."""
    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt  # type: ignore
    except ImportError:
        bt = None

    if bt is not None and not getattr(bt, "_baseline_patchify_fixed", False):
        import torch

        def _patchify_pqc(imgs: Any, p: int) -> Any:
            is_batch = imgs.ndim == 4
            if not is_batch:
                imgs = imgs.unsqueeze(0)
            x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p)
            x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _patchify_pqc
        bt._baseline_patchify_fixed = True

    vit = getattr(getattr(pipeline, "bagel", None), "vit_model", None)
    post_ln = getattr(getattr(vit, "vision_model", None), "post_layernorm", None) if vit is not None else None
    if vit is not None and post_ln is not None and not getattr(vit, "_baseline_post_ln_fixed", False):
        orig_fwd = vit.forward
        vit.forward = lambda *args, **kwargs: post_ln(orig_fwd(*args, **kwargs))
        vit._baseline_post_ln_fixed = True


def load_vanilla_bagel(
    model_dir: Path,
    *,
    device_index: int = 0,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    world_size: int = 1,
    rank: int = 0,
    dist_init_method: str | None = None,
) -> Any:
    """Load unmodified upstream `vllm-omni 0.30.0` `BagelPipeline` with zero Crossfade hooks."""
    import torch
    from vllm.config import set_current_vllm_config  # type: ignore
    from vllm.config.load import LoadConfig  # type: ignore
    from vllm_omni.diffusion.data import OmniDiffusionConfig  # type: ignore
    from vllm_omni.diffusion.distributed.parallel_state import (  # type: ignore
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context  # type: ignore
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader  # type: ignore
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config  # type: ignore
    from vllm_omni.platforms import current_omni_platform  # type: ignore

    device = torch.device(f"cuda:{device_index}") if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    current_omni_platform.set_device(device)

    sp_size = max(1, int(ulysses_degree) * int(ring_degree))
    already_dist = bool(torch.distributed.is_available() and torch.distributed.is_initialized())
    if already_dist:
        eff_world = max(sp_size, int(torch.distributed.get_world_size()))
        eff_rank = int(torch.distributed.get_rank())
    else:
        eff_world = max(sp_size, int(world_size))
        eff_rank = int(rank)
    dp_size = max(1, eff_world // sp_size)
    od_kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "model_class_name": "BagelPipeline",
        "dtype": torch.bfloat16,
        "num_gpus": eff_world,
        "distributed_executor_backend": "uni" if eff_world == 1 else "mp",
        "trust_remote_code": True,
        "enforce_eager": True,
    }
    od_cfg = OmniDiffusionConfig(**od_kwargs)
    if hasattr(od_cfg, "parallel_config"):
        od_cfg.parallel_config.data_parallel_size = dp_size
        od_cfg.parallel_config.ulysses_degree = int(ulysses_degree)
        od_cfg.parallel_config.ring_degree = int(ring_degree)
        if hasattr(od_cfg.parallel_config, "sequence_parallel_size"):
            od_cfg.parallel_config.sequence_parallel_size = sp_size

    vllm_cfg = create_diffusion_vllm_config(device, od_cfg)
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_cfg)
    loader = DiffusersPipelineLoader(LoadConfig(), od_cfg)

    if dist_init_method is None:
        init_file = Path(tempfile.gettempdir()) / f"bl-bagel-r{eff_rank}-{os.getpid()}-{time.time_ns()}"
        atexit.register(lambda p=init_file: p.unlink(missing_ok=True))
        dist_init_method = f"file://{init_file.as_posix()}"

    with set_forward_context(vllm_config=vllm_cfg, omni_diffusion_config=od_cfg), set_current_vllm_config(vllm_cfg):
        init_distributed_environment(
            world_size=eff_world,
            rank=eff_rank,
            distributed_init_method=dist_init_method,
            local_rank=int(device_index),
        )
        current_omni_platform.set_device(device)
        pc = od_cfg.parallel_config
        initialize_model_parallel(
            data_parallel_size=dp_size,
            cfg_parallel_size=pc.cfg_parallel_size,
            sequence_parallel_size=sp_size,
            ulysses_degree=int(ulysses_degree),
            ring_degree=int(ring_degree),
            allgather_degree=pc.allgather_degree,
            tensor_parallel_size=pc.tensor_parallel_size,
            pipeline_parallel_size=pc.pipeline_parallel_size,
            fully_shard_degree=pc.hsdp_shard_size if pc.use_hsdp else 1,
            enable_expert_parallel=pc.enable_expert_parallel,
            use_hsdp=pc.use_hsdp,
        )
        pipe = loader.load_model(load_device=str(device))

    apply_symmetric_vit_fix(pipe)
    pipe.eval()
    pipe.device = device
    return pipe


def _resolve_internvlu_vendor_dir(model_dir: Path, vendor_dir: Path | None) -> Path | None:
    cands: list[Path] = []
    if vendor_dir is not None:
        cands.append(Path(vendor_dir))
    env_v = os.environ.get("INTERNVLU_VENDOR_DIR", "").strip()
    if env_v:
        cands.append(Path(env_v))
    cands.extend([
        model_dir.parent.parent / "vendor" / "internvlu_pkg",
        Path("/shared/data/MORPHSERVE/vendor/internvlu_pkg"),
    ])
    for c in cands:
        if c.is_dir():
            return c
    return vendor_dir


def install_stock_internvlu_shims(vendor_dir: Path | None = None) -> None:
    """Install offline `timm` / `transformers>=5` compat shims for upstream `InternVLUPipeline`."""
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
                return x

        t_mod, l_mod = types.ModuleType("timm"), types.ModuleType("timm.layers")
        t_mod.__spec__ = importlib.machinery.ModuleSpec("timm", loader=None)
        l_mod.__spec__ = importlib.machinery.ModuleSpec("timm.layers", loader=None)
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
                mod.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
                sys.modules[mod_name] = mod
            for k, v in attrs.items():
                if not hasattr(mod, k):
                    setattr(mod, k, v)
    except ImportError:
        pass


def load_vanilla_internvlu(
    model_dir: Path,
    *,
    vendor_dir: Path | None = None,
    device_index: int = 0,
    load_vlm_on_gpu: bool = True,
    load_dit_on_gpu: bool = True,
    load_vae_on_gpu: bool = True,
) -> Any:
    """Load unmodified upstream `InternVLUPipeline` with zero Crossfade VMM/paging hooks."""
    import torch

    eff_v = _resolve_internvlu_vendor_dir(Path(model_dir), vendor_dir)
    install_stock_internvlu_shims(eff_v)

    from diffusers.models import AutoencoderKLQwenImage  # type: ignore
    from diffusers.schedulers import DPMSolverMultistepScheduler  # type: ignore
    from internvlu import InternVLUPipeline  # type: ignore
    from internvlu.diffusion import InternVLUGenerationDecoder  # type: ignore
    from internvlu.processing_internvlu import InternVLUProcessor  # type: ignore
    from internvlu.vlm import InternVLUChatModel  # type: ignore
    from internvlu.vlm.modeling_intern_vit import InternVisionModel  # type: ignore

    for cls_m in (InternVLUChatModel, InternVisionModel, InternVLUGenerationDecoder):
        if not getattr(cls_m, "_bl_post_init_patched", False):

            def _make_init(fn: Any):
                def _wrapped(self: Any, *a: Any, **kw: Any) -> None:
                    fn(self, *a, **kw)
                    if "all_tied_weights_keys" not in self.__dict__:
                        self.all_tied_weights_keys = {}

                return _wrapped

            cls_m.__init__ = _make_init(cls_m.__init__)
            cls_m._bl_post_init_patched = True

    if not getattr(InternVLUProcessor, "_bl_proc_patched", False):
        from internvlu.vlm.constants import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN  # type: ignore

        def _proc_init(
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

        def _merge_kwargs(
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

        InternVLUProcessor.__init__ = _proc_init
        InternVLUProcessor._merge_kwargs = _merge_kwargs
        InternVLUProcessor._bl_proc_patched = True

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

    class _MutableDict(dict):
        def __getattr__(self, name: str) -> Any:
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name: str, value: Any) -> None:
            self[name] = value

    scheduler._internal_dict = _MutableDict(dict(scheduler.config))
    processor = InternVLUProcessor.from_pretrained(str(model_dir / "processor"), local_files_only=True)

    lm = getattr(vlm, "language_model", None)
    if lm is not None and hasattr(lm, "forward"):
        orig_fwd = lm.forward
        if "padding_type" not in inspect.signature(orig_fwd).parameters:

            def _safe_fwd(*a: Any, **kw: Any) -> Any:
                kw.pop("padding_type", None)
                return orig_fwd(*a, **kw)

            lm.forward = _safe_fwd
        if getattr(lm, "generation_config", None) is not None and lm.generation_config.pad_token_id is None:
            lm.generation_config.pad_token_id = processor.tokenizer.eos_token_id

    pipe = InternVLUPipeline(
        vlm=vlm, generation_decoder=generation_decoder, vae=vae, scheduler=scheduler, processor=processor
    )
    for mod, on_gpu in (
        (pipe.vlm, load_vlm_on_gpu),
        (pipe.generation_decoder, load_dit_on_gpu),
        (pipe.vae, load_vae_on_gpu),
    ):
        if on_gpu:
            mod.to(dev)
        else:
            mod.to("cpu")

    for root_mod, on_gpu in (
        (pipe.vlm, load_vlm_on_gpu),
        (pipe.generation_decoder, load_dit_on_gpu),
        (pipe.vae, load_vae_on_gpu),
    ):
        tgt = dev if on_gpu else torch.device("cpu")
        for mod in root_mod.modules():
            if hasattr(mod, "all_inv_freqs") and hasattr(mod, "axes_dim") and hasattr(mod, "theta"):
                inv_f = getattr(mod, "all_inv_freqs", None)
                if inv_f is None or getattr(inv_f, "is_meta", False) or inv_f.device != tgt:
                    mod.all_inv_freqs = torch.cat(
                        [
                            1.0 / torch.pow(mod.theta, torch.arange(0, dim, 2, device=tgt, dtype=torch.float32).div(dim))
                            for dim in mod.axes_dim
                        ],
                        dim=0,
                    ).float()
        root_mod.eval()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.device = dev
    return pipe


# ==================== Genuine Dormant-Weight Unloading (Static Fission) ====================


def drop_bagel_gen_weights(pipeline: Any) -> int:
    """Unload dormant `moe_gen` generation-expert parameters (~12.21 GiB) on BAGEL Und ranks."""
    import torch

    freed = 0
    llm = getattr(getattr(pipeline, "bagel", None), "language_model", None)
    layers = getattr(getattr(llm, "model", llm), "layers", None) or []
    for layer in layers:
        for name, param in layer.named_parameters():
            if "moe_gen" in name and param is not None:
                if getattr(param, "is_cuda", False):
                    freed += int(param.numel()) * int(param.element_size())
                    param.data = torch.empty((0,), dtype=param.dtype, device="cpu")
    vae = getattr(pipeline, "vae", None)
    if vae is not None and hasattr(vae, "parameters"):
        for p in vae.parameters():
            if getattr(p, "is_cuda", False):
                freed += int(p.numel()) * int(p.element_size())
                p.data = torch.empty((0,), dtype=p.dtype, device="cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed


def drop_internvlu_role_weights(pipeline: Any, role: str) -> int:
    """Unload dormant modules on InternVL-U Static-Fission ranks (`und` drops DiT+VAE, `gen` drops VLM)."""
    import torch

    freed = 0
    targets = []
    if role == "und":
        for attr in ("generation_decoder", "vae"):
            m = getattr(pipeline, attr, None)
            if m is not None:
                targets.append(m)
    elif role == "gen":
        m = getattr(pipeline, "vlm", None)
        if m is not None:
            targets.append(m)

    for mod in targets:
        if hasattr(mod, "parameters"):
            for p in mod.parameters():
                if getattr(p, "is_cuda", False):
                    freed += int(p.numel()) * int(p.element_size())
                    p.data = torch.empty((0,), dtype=p.dtype, device="cpu")
        if hasattr(mod, "buffers"):
            for b in mod.buffers():
                if getattr(b, "is_cuda", False):
                    freed += int(b.numel()) * int(b.element_size())
                    b.data = torch.empty((0,), dtype=b.dtype, device="cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed


# ==================== Pure PyTorch Synchronous CPU Offloader (Naive-Offload) ====================


class NaivePyTorchCpuOffloader:
    """Faithful `diffusers`-style synchronous CPU weight offloader (private CPU copy per worker, zero VMM)."""

    def __init__(self, modules: list[Any], *, device: Any, param_filter: Callable[[str], bool] | None = None) -> None:
        self.device = device
        self._params: list[tuple[Any, Any]] = []  # (nn.Parameter, private CPU tensor)
        self._resident = False
        self.total_bytes = 0
        self.swap_in_calls = 0
        self.swap_out_calls = 0

        import torch

        seen: set[int] = set()
        for mod in modules:
            if mod is None or not hasattr(mod, "named_parameters"):
                continue
            for name, p in mod.named_parameters():
                if id(p) in seen:
                    continue
                if param_filter is not None and not param_filter(name):
                    continue
                seen.add(id(p))
                cpu_copy = p.data.detach().to("cpu", copy=True)
                self.total_bytes += int(cpu_copy.numel()) * int(cpu_copy.element_size())
                p.data = torch.empty((0,), dtype=cpu_copy.dtype, device="cpu")
                self._params.append((p, cpu_copy))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def is_resident(self) -> bool:
        return self._resident

    def swap_in_sync(self) -> float:
        """Synchronously copy all managed parameters from private CPU memory to GPU HBM."""
        if self._resident or not self._params:
            return 0.0
        import torch

        t0 = time.perf_counter()
        for p, cpu_t in self._params:
            p.data = cpu_t.to(self.device, non_blocking=False)
        if torch.cuda.is_available() and getattr(self.device, "type", "") == "cuda":
            torch.cuda.synchronize(self.device)
        self._resident = True
        self.swap_in_calls += 1
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def swap_out_sync(self) -> None:
        """Drop GPU copies and flush PyTorch caching allocator."""
        if not self._resident or not self._params:
            return
        import torch

        for p, cpu_t in self._params:
            p.data = torch.empty((0,), dtype=cpu_t.dtype, device="cpu")
        self._resident = False
        self.swap_out_calls += 1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==================== NaiveCache Serialization (Plain PyTorch, Zero VMM) ====================


def naive_cache_bytes(cache: Any) -> int:
    if cache is None:
        return 0
    total = 0
    for attr in ("key_cache", "value_cache"):
        cont = getattr(cache, attr, None)
        if isinstance(cont, dict):
            vals = cont.values()
        elif isinstance(cont, list):
            vals = cont
        else:
            vals = ()
        for t in vals:
            if t is not None and hasattr(t, "numel") and hasattr(t, "element_size"):
                total += int(t.numel()) * int(t.element_size())
    return total


def pack_naive_cache(cache: Any, kv_lens: list[int], ropes: list[int]) -> tuple[bytes, dict[str, Any]]:
    """Serialize a stock `NaiveCache` into contiguous bytes + descriptor metadata."""
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    num_layers = int(getattr(cache, "num_layers", 0) or len(getattr(cache, "key_cache", ())))
    kc = getattr(cache, "key_cache", {})
    vc = getattr(cache, "value_cache", {})
    chunks: list[bytes] = []
    layers_meta: list[dict[str, Any] | None] = []
    offset = 0
    for lidx in range(num_layers):
        k = kc.get(lidx) if isinstance(kc, dict) else (kc[lidx] if lidx < len(kc) else None)
        v = vc.get(lidx) if isinstance(vc, dict) else (vc[lidx] if lidx < len(vc) else None)
        if k is None or v is None or torch is None:
            layers_meta.append(None)
            continue
        kb = k.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        vb = v.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        layers_meta.append({
            "k_shape": list(k.shape),
            "v_shape": list(v.shape),
            "dtype": str(k.dtype).removeprefix("torch."),
            "k_off": offset,
            "k_len": len(kb),
            "v_off": offset + len(kb),
            "v_len": len(vb),
        })
        chunks.extend((kb, vb))
        offset += len(kb) + len(vb)
    raw = b"".join(chunks)
    meta = {
        "total_bytes": len(raw),
        "num_layers": num_layers,
        "kv_lens": list(kv_lens),
        "ropes": list(ropes),
        "layers": layers_meta,
    }
    return raw, meta


def unpack_naive_cache(raw: bytes, meta: dict[str, Any], cache: Any, *, device: Any) -> tuple[list[int], list[int]]:
    """Reconstruct a stock `NaiveCache` on `device` from packed bytes + metadata."""
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    mv = memoryview(raw)
    kc, vc = cache.key_cache, cache.value_cache
    for lidx, entry in enumerate(meta.get("layers") or ()):
        if entry is None or torch is None:
            continue
        dt = getattr(torch, str(entry["dtype"]))
        if int(entry["k_len"]) == 0:
            k_t = torch.empty(entry["k_shape"], dtype=dt, device=device)
        else:
            k_u8 = torch.frombuffer(bytearray(mv[entry["k_off"] : entry["k_off"] + entry["k_len"]]), dtype=torch.uint8)
            k_t = k_u8.view(dt).reshape(entry["k_shape"]).to(device)
        if int(entry["v_len"]) == 0:
            v_t = torch.empty(entry["v_shape"], dtype=dt, device=device)
        else:
            v_u8 = torch.frombuffer(bytearray(mv[entry["v_off"] : entry["v_off"] + entry["v_len"]]), dtype=torch.uint8)
            v_t = v_u8.view(dt).reshape(entry["v_shape"]).to(device)
        kc[lidx] = k_t
        vc[lidx] = v_t
    return list(meta.get("kv_lens") or [0]), list(meta.get("ropes") or [0])


def pack_bridge_dict(bridge: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Serialize InternVL-U bridge dict into contiguous bytes + tree metadata (neutral pure PyTorch)."""
    import torch

    chunks: list[bytes] = []
    offset = 0

    def _rec(val: Any) -> Any:
        nonlocal offset
        if val is None:
            return {"k": "none"}
        if torch.is_tensor(val):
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

    tree = {k: _rec(v) for k, v in bridge.items()}
    blob = b"".join(chunks)
    return blob, {"total_bytes": len(blob), "tree": tree}


def unpack_bridge_dict(raw: bytes, meta: dict[str, Any], *, device: Any) -> dict[str, Any]:
    import torch

    mv = memoryview(raw)

    def _rec(node: Any) -> Any:
        k = node.get("k")
        if k == "none":
            return None
        if k == "const":
            return node["v"]
        if k == "list":
            return [_rec(x) for x in node["v"]]
        dt = getattr(torch, str(node["dtype"]))
        if int(node["len"]) == 0:
            return torch.empty(node["shape"], dtype=dt, device=device)
        u8 = torch.frombuffer(bytearray(mv[node["off"] : node["off"] + node["len"]]), dtype=torch.uint8)
        return u8.view(dt).reshape(node["shape"]).to(device)

    return {k: _rec(v) for k, v in (meta.get("tree") or {}).items()}


# ==================== Stock BAGEL & InternVL-U Turn Executors ====================


def _is_real_bagel(pipe: Any) -> bool:
    bagel = getattr(pipe, "bagel", None)
    return bool(
        bagel is not None
        and callable(getattr(bagel, "prepare_prompts", None))
        and callable(getattr(bagel, "forward_cache_update_text", None))
        and callable(getattr(bagel, "generate_text", None))
    )


def _is_real_internvlu(pipe: Any) -> bool:
    return bool(
        hasattr(pipe, "image_pipeline")
        and hasattr(pipe, "processor")
        and hasattr(pipe, "vlm")
        and callable(getattr(pipe, "_prepare_diffusion_inputs", None))
    )


@dataclass
class VanillaSessionCtx:
    past_key_values: Any
    kv_lens: list[int] = field(default_factory=lambda: [0])
    ropes: list[int] = field(default_factory=lambda: [0])
    last_pil_image: Any = None
    history: list[tuple[str, str]] = field(default_factory=list)
    bridge_inputs: dict[str, Any] = field(default_factory=dict)
    bridge_bytes: int = 0


class VanillaBagelExecutor:
    """Executes stock `vllm-omni 0.30.0` `BagelPipeline` turns with ZERO Crossfade optimizations."""

    def __init__(
        self,
        pipeline: Any,
        *,
        bench_root: Path,
        device: Any = None,
        cache_factory: Callable[[int], Any] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.bench_root = Path(bench_root)
        self.is_real = _is_real_bagel(pipeline)
        self.device = device or getattr(pipeline, "device", "cpu")
        self.num_layers = (
            int(pipeline.bagel.config.llm_config.num_hidden_layers)
            if self.is_real
            else int(getattr(pipeline, "num_layers", 28))
        )
        self._cache_factory = cache_factory or (lambda nl: resolve_stock_naive_cache_cls()(nl))
        self._img_cache: dict[str, Any] = {}

    def new_session(self) -> VanillaSessionCtx:
        return VanillaSessionCtx(past_key_values=self._cache_factory(self.num_layers))

    def _load_pil(self, rel_path: str) -> Any:
        cached = self._img_cache.get(rel_path)
        if cached is not None:
            return cached
        from PIL import Image

        p = Path(rel_path) if os.path.isabs(rel_path) else (self.bench_root / rel_path)
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            im.load()
        if len(self._img_cache) < 256:
            self._img_cache[rel_path] = im
        return im

    def _update_text(self, ctx: VanillaSessionCtx, prompt: str) -> None:
        import torch

        clean = str(prompt).removeprefix("<|im_start|>").removesuffix("<|im_end|>")
        dev_type = getattr(self.device, "type", "cpu")
        inp, nl, nr = self.pipeline.bagel.prepare_prompts(
            curr_kvlens=ctx.kv_lens,
            curr_rope=ctx.ropes,
            prompts=[clean],
            tokenizer=self.pipeline.tokenizer,
            new_token_ids=self.pipeline.new_token_ids,
        )
        inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.inference_mode(), torch.autocast(device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16):
            ctx.past_key_values = self.pipeline.bagel.forward_cache_update_text(ctx.past_key_values, **inp)
        ctx.kv_lens, ctx.ropes = nl, nr

    def _update_image(self, ctx: VanillaSessionCtx, pil_img: Any, *, update_vae: bool, update_vit: bool) -> None:
        import numpy as np
        import torch

        dev_type = getattr(self.device, "type", "cpu")
        ac = dev_type != "cpu"
        with torch.inference_mode():
            if update_vae and getattr(self.pipeline, "vae", None) is not None:
                vi, nl, nr = self.pipeline.bagel.prepare_vae_images(
                    curr_kvlens=ctx.kv_lens,
                    curr_rope=ctx.ropes,
                    images=[pil_img],
                    transforms=lambda v: (
                        torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0
                    ).permute(2, 0, 1),
                    new_token_ids=self.pipeline.new_token_ids,
                )
                vi = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in vi.items()}
                with torch.autocast(device_type=dev_type, enabled=ac, dtype=torch.bfloat16):
                    ctx.past_key_values = self.pipeline.bagel.forward_cache_update_vae(
                        self.pipeline.vae, ctx.past_key_values, **vi
                    )
                ctx.kv_lens, ctx.ropes = nl, nr

            if update_vit:
                vti, nlv, nrv = self.pipeline.bagel.prepare_vit_images(
                    curr_kvlens=ctx.kv_lens,
                    curr_rope=ctx.ropes,
                    images=[pil_img],
                    transforms=lambda v: self.pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0],
                    new_token_ids=self.pipeline.new_token_ids,
                )
                vti = {
                    k: (v.to(self.device) if torch.is_tensor(v) else v)
                    for k, v in vti.items()
                    if k not in ("packed_indexes", "packed_key_value_indexes", "key_values_lens")
                }
                with torch.autocast(device_type=dev_type, enabled=ac, dtype=torch.bfloat16):
                    ctx.past_key_values = self.pipeline.bagel.forward_cache_update_vit(ctx.past_key_values, **vti)
                ctx.kv_lens, ctx.ropes = nlv, nrv

    def run_ar(
        self,
        ctx: VanillaSessionCtx,
        *,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        update_vae: bool = False,
        prepare_for_dit: bool = False,
        enq_s: float | None = None,
    ) -> dict[str, Any]:
        del prepare_for_dit
        t0 = time.perf_counter() if enq_s is None else float(enq_s)
        if not self.is_real:
            fn = getattr(self.pipeline, "generate_text", None)
            txt = str(fn(prompt, max_new_tokens=max_tokens)) if callable(fn) else f"vanilla_ar_toks{max_tokens}"
            dt = max(1.0, (time.perf_counter() - t0) * 1000.0)
            return {
                "status": "ok",
                "text": txt,
                "ttft_ms": round(dt, 2),
                "tpots_ms": [round(dt / max(1, max_tokens), 2)] * max(0, max_tokens - 1),
                "kv_bytes": max(4096, naive_cache_bytes(ctx.past_key_values)),
            }

        import torch

        if use_prev_image and ctx.last_pil_image is not None:
            self._update_image(ctx, ctx.last_pil_image, update_vae=update_vae, update_vit=True)
        for ip in image_paths:
            self._update_image(ctx, self._load_pil(str(ip)), update_vae=update_vae, update_vit=True)
        self._update_text(ctx, prompt)

        st = {
            k: (v.to(self.device) if torch.is_tensor(v) else v)
            for k, v in self.pipeline.bagel.prepare_start_tokens(
                ctx.kv_lens, ctx.ropes, self.pipeline.new_token_ids
            ).items()
        }
        dev_type = getattr(self.device, "type", "cpu")
        is_cuda = dev_type == "cuda"
        tok_events: list[Any] = []
        stream = torch.cuda.current_stream(self.device) if is_cuda else None
        if is_cuda:
            hook = self.pipeline.bagel.language_model.lm_head.register_forward_hook(
                lambda _m, _i, _o: (ev := torch.cuda.Event(enable_timing=True), ev.record(stream), tok_events.append(ev))
                and None
            )
            ev_after = torch.cuda.Event(enable_timing=True)
        else:
            hook = None
            ev_after = None

        try:
            with torch.inference_mode(), torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                tok_ids = self.pipeline.bagel.generate_text(
                    past_key_values=ctx.past_key_values,
                    max_length=max(1, int(max_tokens)),
                    do_sample=False,
                    temperature=0.0,
                    end_token_id=int(self.pipeline.new_token_ids["eos_token_id"]),
                    **st,
                )
            if is_cuda and ev_after is not None:
                ev_after.record(stream)
        finally:
            if hook is not None:
                hook.remove()

        if is_cuda and stream is not None:
            stream.synchronize()
        total_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        gen_ids = (
            [int(x) for x in (tok_ids[:, 0] if tok_ids.ndim >= 2 else tok_ids.reshape(-1)).detach().cpu().tolist()]
            if torch.is_tensor(tok_ids)
            else [int(x) for x in tok_ids]
        )
        kc = getattr(ctx.past_key_values, "key_cache", None)
        k0 = kc.get(0) if isinstance(kc, dict) else (kc[0] if isinstance(kc, list) and kc else None)
        if torch.is_tensor(k0):
            actual_len = int(k0.shape[0])
            ctx.ropes = [int(ctx.ropes[0]) + max(0, actual_len - int(ctx.kv_lens[0]))]
            ctx.kv_lens = [actual_len]
        else:
            ctx.kv_lens = [kl + len(gen_ids) for kl in ctx.kv_lens]
            ctx.ropes = [r + len(gen_ids) for r in ctx.ropes]
        txt = self.pipeline.tokenizer.decode(gen_ids) if gen_ids else ""
        if tok_events and ev_after is not None:
            ttft_ms = max(0.0, total_ms - max(0.0, float(tok_events[0].elapsed_time(ev_after))))
            tpots = [
                round(max(0.0, float(tok_events[i - 1].elapsed_time(tok_events[i]))), 2)
                for i in range(1, len(tok_events))
            ]
        else:
            ttft_ms, tpots = total_ms, []
        return {
            "status": "ok",
            "text": txt,
            "ttft_ms": round(ttft_ms, 2),
            "tpots_ms": tpots,
            "kv_bytes": max(4096, naive_cache_bytes(ctx.past_key_values)),
        }

    def run_dit(
        self,
        ctx: VanillaSessionCtx,
        *,
        prompt: str,
        height: int = 512,
        width: int = 512,
        dit_steps: int = 20,
        seed: int = 42,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        on_step_boundary: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not self.is_real:
            gen_fn = getattr(self.pipeline, "generate_image", None)
            if callable(on_step_boundary):
                for s in range(max(1, int(dit_steps))):
                    if callable(gen_fn):
                        gen_fn(prompt, height=height, width=width, num_inference_steps=1, seed=seed)
                    on_step_boundary(s)
            elif callable(gen_fn):
                gen_fn(prompt, height=height, width=width, num_inference_steps=dit_steps, seed=seed)
            return {
                "status": "ok",
                "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "vae_ms": 0.0,
                "kv_bytes": max(4096, naive_cache_bytes(ctx.past_key_values)),
            }

        import torch

        if use_prev_image and ctx.last_pil_image is not None:
            self._update_image(ctx, ctx.last_pil_image, update_vae=True, update_vit=True)
        for ip in image_paths:
            self._update_image(ctx, self._load_pil(str(ip)), update_vae=True, update_vit=True)
        self._update_text(ctx, prompt)

        sp_cls = resolve_stock_sampling_params_cls()
        sampling = sp_cls(
            height=int(height),
            width=int(width),
            num_inference_steps=int(dit_steps),
            seed=int(seed),
            extra_args={
                "cfg_text_scale": 4.0,
                "cfg_img_scale": 1.5,
                "cfg_interval": [0.4, 1.0],
                "cfg_renorm_type": "global",
                "cfg_renorm_min": 0.0,
                "timestep_shift": 3.0,
            },
        )
        sampling.past_key_values = ctx.past_key_values
        sampling.kv_metadata = {"ropes": list(ctx.ropes), "image_shape": [int(height), int(width)]}

        dev_type = getattr(self.device, "type", "cpu")
        is_cuda = dev_type == "cuda"

        # Optional step-boundary callback (used strictly by TetriServe round/step boundary pausing).
        hooked_attr: str | None = None
        orig_step_fn = None
        step_counter = [0]
        if callable(on_step_boundary) and hasattr(self.pipeline, "bagel"):
            bagel_mod = self.pipeline.bagel
            for cand in ("predict_noise_maybe_with_cfg", "predict_noise_with_multi_branch_cfg", "predict_noise", "forward"):
                fn = getattr(bagel_mod, cand, None)
                if callable(fn):
                    hooked_attr = cand
                    orig_step_fn = fn
                    break
            if hooked_attr is not None and orig_step_fn is not None:

                def _step_wrapped(*a: Any, **kw: Any) -> Any:
                    out = orig_step_fn(*a, **kw)
                    idx = step_counter[0]
                    step_counter[0] += 1
                    on_step_boundary(idx)
                    return out

                setattr(bagel_mod, hooked_attr, _step_wrapped)

        try:
            with torch.inference_mode():
                prep = self.pipeline._forward_single(
                    {"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True
                )
                gp, img_shape = prep["gen_params"], prep["image_shape"]
                with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                    latents, *_ = self.pipeline.bagel.generate_image(
                        past_key_values=prep["gen_context"]["past_key_values"],
                        cfg_text_past_key_values=prep["cfg_text_context"]["past_key_values"],
                        cfg_img_past_key_values=prep["cfg_img_context"]["past_key_values"],
                        num_timesteps=gp.num_timesteps,
                        timestep_shift=gp.timestep_shift,
                        cfg_text_scale=gp.cfg_text_scale,
                        cfg_img_scale=gp.cfg_img_scale,
                        cfg_interval=gp.cfg_interval,
                        cfg_renorm_min=gp.cfg_renorm_min,
                        cfg_renorm_type=gp.cfg_renorm_type,
                        **prep["generation_input"],
                        cfg_text_packed_position_ids=prep["cfg_text_packed_position_ids"],
                        cfg_img_packed_position_ids=prep["cfg_img_packed_position_ids"],
                        return_trajectory_latents=False,
                        scheduler=self.pipeline.scheduler,
                        scheduler_kwargs=self.pipeline.scheduler_kwargs,
                    )
                    t_vae0 = time.perf_counter()
                    pil_out = self.pipeline._decode_image_from_latent(
                        self.pipeline.bagel, self.pipeline.vae, latents[0], img_shape
                    )
                    if is_cuda:
                        torch.cuda.current_stream(self.device).synchronize()
                    vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
                ctx.last_pil_image = pil_out[0] if (isinstance(pil_out, (list, tuple)) and pil_out) else pil_out
        finally:
            if hooked_attr is not None and orig_step_fn is not None:
                setattr(self.pipeline.bagel, hooked_attr, orig_step_fn)

        return {
            "status": "ok",
            "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, naive_cache_bytes(ctx.past_key_values)),
        }


class VanillaInternVluExecutor:
    """Executes stock upstream `InternVLUPipeline` turns with ZERO Crossfade optimizations."""

    def __init__(self, pipeline: Any, *, device: Any = None) -> None:
        self.pipeline = pipeline
        self.is_real = _is_real_internvlu(pipeline)
        self.device = device or getattr(pipeline, "device", "cpu")

    def new_session(self) -> VanillaSessionCtx:
        return VanillaSessionCtx(past_key_values=None)

    def _load_pil(self, ctx: VanillaSessionCtx, image_paths: tuple[str, ...], use_prev_image: bool) -> Any:
        if use_prev_image and ctx.last_pil_image is not None:
            return ctx.last_pil_image
        if image_paths:
            from PIL import Image

            with Image.open(image_paths[0]) as raw:
                im = raw.convert("RGB")
                im.load()
            ctx.last_pil_image = im
            return im
        return None

    def prepare_bridge(
        self, ctx: VanillaSessionCtx, prompt: str, *, pil_img: Any = None, height: int = 512, width: int = 512
    ) -> dict[str, Any]:
        if not self.is_real:
            fn = getattr(self.pipeline, "prepare_diffusion_inputs", None)
            ctx.bridge_inputs = dict(fn(prompt)) if callable(fn) else {"prompt": prompt}
            blob, _ = pack_bridge_dict(ctx.bridge_inputs)
            ctx.bridge_bytes = max(len(blob), 450 * 1024)
            return ctx.bridge_inputs

        import torch

        img_proc = self.pipeline.processor.image_gen_processor
        stride = int(img_proc.merge_size) * int(img_proc.patch_size)
        gh = max(stride, (int(height) // stride) * stride)
        gw = max(stride, (int(width) // stride) * stride)
        with torch.inference_mode():
            inp = self.pipeline.processor(
                prompt=prompt,
                image=pil_img,
                generation_mode="image",
                padding=True,
                return_tensors="pt",
                height=gh,
                width=gw,
            )
            inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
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
        if getattr(self.device, "type", "") == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        ctx.bridge_inputs = dict(diff_inp)
        blob, _ = pack_bridge_dict(ctx.bridge_inputs)
        ctx.bridge_bytes = len(blob)
        return ctx.bridge_inputs

    def run_ar(
        self,
        ctx: VanillaSessionCtx,
        *,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
        enq_s: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter() if enq_s is None else float(enq_s)
        if not self.is_real:
            fn = getattr(self.pipeline, "chat", None)
            txt = str(fn(prompt, max_new_tokens=max_tokens)) if callable(fn) else f"ivlu_ar_{max_tokens}"
            ctx.history.append((prompt, txt))
            if prepare_for_dit:
                self.prepare_bridge(ctx, prompt)
            dt = max(1.0, (time.perf_counter() - t0) * 1000.0)
            return {
                "status": "ok",
                "text": txt,
                "ttft_ms": round(dt, 2),
                "tpots_ms": [round(dt / max(1, max_tokens), 2)] * max(0, max_tokens - 1),
                "bridge_bytes": ctx.bridge_bytes,
                "kv_bytes": max(4096, ctx.bridge_bytes),
            }

        import torch
        from transformers.generation.streamers import BaseStreamer  # type: ignore

        stamps: list[float] = []

        class _Streamer(BaseStreamer):
            def __init__(self) -> None:
                self._skipped = False

            def put(self, value: Any) -> None:
                ndim = int(getattr(value, "ndim", 1))
                if not self._skipped:
                    self._skipped = True
                    if ndim >= 2:
                        return
                stamps.append(time.perf_counter())

            def end(self) -> None:
                return None

        pil_img = self._load_pil(ctx, image_paths, use_prev_image)
        eff_prompt = prompt
        if ctx.history:
            lines = []
            for q, a in ctx.history[-6:]:
                lines.append(f"User: {q}")
                lines.append(f"Assistant: {a}")
            lines.append(f"User: {prompt}")
            eff_prompt = "\n".join(lines)

        with torch.inference_mode():
            inputs = self.pipeline.processor(
                prompt=eff_prompt, image=pil_img, generation_mode="text", padding=True, return_tensors="pt"
            )
            inputs = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
            raw_out = self.pipeline._generate(
                **inputs, max_new_tokens=max(1, int(max_tokens)), do_sample=False, streamer=_Streamer()
            )
        if getattr(self.device, "type", "") == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        dt_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        gen_obj = getattr(raw_out, "generate_output", raw_out)
        if torch.is_tensor(gen_obj):
            seq = gen_obj[0] if gen_obj.ndim >= 2 else gen_obj
            tok_seq = [int(x) for x in seq.detach().cpu().tolist()]
            txt = self.pipeline.tokenizer.decode(tok_seq, skip_special_tokens=True).strip()
        else:
            tok_seq = []
            txt = str(gen_obj).strip()
        ctx.history.append((prompt, txt))
        if stamps:
            ttft_ms = round(max(0.0, (stamps[0] - t0) * 1000.0), 2)
            tpots = [round(max(0.0, (stamps[i] - stamps[i - 1]) * 1000.0), 2) for i in range(1, len(stamps))]
        else:
            n_est = max(1, len(tok_seq))
            ttft_ms = round(dt_ms / n_est, 2)
            tpots = [round(dt_ms / n_est, 2)] * max(0, n_est - 1)
        if prepare_for_dit:
            self.prepare_bridge(ctx, prompt, pil_img=pil_img)
        return {
            "status": "ok",
            "text": txt,
            "ttft_ms": ttft_ms,
            "tpots_ms": tpots,
            "bridge_bytes": ctx.bridge_bytes,
            "kv_bytes": max(4096, ctx.bridge_bytes),
        }

    def run_dit(
        self,
        ctx: VanillaSessionCtx,
        *,
        prompt: str,
        height: int = 512,
        width: int = 512,
        dit_steps: int = 20,
        seed: int = 42,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        on_step_boundary: Callable[[int], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not self.is_real:
            gen_fn = getattr(self.pipeline, "generate_image", None)
            if callable(on_step_boundary):
                for s in range(max(1, int(dit_steps))):
                    if callable(gen_fn):
                        gen_fn(prompt=prompt, height=height, width=width, num_inference_steps=1)
                    on_step_boundary(s)
            elif callable(gen_fn):
                gen_fn(prompt=prompt, height=height, width=width, num_inference_steps=dit_steps)
            return {
                "status": "ok",
                "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "vae_ms": 0.0,
                "kv_bytes": max(4096, ctx.bridge_bytes),
            }

        import torch
        from PIL import Image

        img_proc = self.pipeline.processor.image_gen_processor
        stride = int(img_proc.merge_size) * int(img_proc.patch_size)
        gh = max(stride, (int(height) // stride) * stride)
        gw = max(stride, (int(width) // stride) * stride)
        if not ctx.bridge_inputs:
            pil_in = self._load_pil(ctx, image_paths, use_prev_image)
            self.prepare_bridge(ctx, prompt, pil_img=pil_in, height=gh, width=gw)

        sched = getattr(getattr(self.pipeline, "image_pipeline", None), "scheduler", None)
        orig_step = getattr(sched, "step", None) if (callable(on_step_boundary) and sched is not None) else None
        step_counter = [0]
        if callable(orig_step):

            def _wrapped_step(*a: Any, **kw: Any) -> Any:
                out = orig_step(*a, **kw)
                idx = step_counter[0]
                step_counter[0] += 1
                on_step_boundary(idx)
                return out

            sched.step = _wrapped_step

        try:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            with torch.inference_mode():
                latents_out = self.pipeline.image_pipeline(
                    **ctx.bridge_inputs,
                    all_cfg_scale=4.5,
                    part_cfg_scale=2.0,
                    num_inference_steps=int(dit_steps),
                    num_images_per_prompt=1,
                    use_resolution_binning=False,
                    height=gh,
                    width=gw,
                    generator=gen,
                    output_type="latent",
                ).images
                t_v0 = time.perf_counter()
                imgs_t = self.pipeline.image_pipeline.latents_to_pixels(latents_out.to(torch.bfloat16))
                if getattr(self.device, "type", "") == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                vae_ms = round((time.perf_counter() - t_v0) * 1000.0, 2)
                if torch.is_tensor(imgs_t):
                    t = imgs_t[0] if imgs_t.ndim == 4 else imgs_t
                    if t.ndim == 3 and t.shape[0] in (1, 3, 4):
                        t = t[:3].permute(1, 2, 0)
                    t = t.float()
                    if float(t.min().item()) < -0.05:
                        t = t * 0.5 + 0.5
                    if float(t.max().item()) <= 1.5:
                        t = t.clamp(0.0, 1.0) * 255.0
                    else:
                        t = t.clamp(0.0, 255.0)
                    ctx.last_pil_image = Image.fromarray(t.to(torch.uint8).contiguous().cpu().numpy()).convert("RGB")
        finally:
            if callable(orig_step) and sched is not None:
                sched.step = orig_step

        return {
            "status": "ok",
            "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, ctx.bridge_bytes),
        }
