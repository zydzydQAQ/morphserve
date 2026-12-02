"""Deep `BagelCPTGAdapter` (`tight_mot`) integrating `BagelSessionContext`, `VmmNaiveCache`, `LayerExpertPager`, and `BagelExecutionInterceptor`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from morphserve.kernels import (
    cow_fork_context,
    decode_latent_to_u8_gpu,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
    rebind_cow_prefix,
)
from morphserve.vmm import (
    ExpertPartitionSpec,
    NumaMemfdMirror,
    TriPoolVMM,
    VmmNaiveCache,
    VmmOutOfMemoryError,
)
from morphserve.worker import (
    ArDecodeTask,
    BagelExecutionInterceptor,
    PreemptionSession,
    UnifiedPreemptiveScheduler,
)

from .base import (
    GpuCPTGAdapterMixin,
    PackedTransferState,
    compute_vmm_available_kv_bytes,
    is_oom_exception,
)

MIB = 1024**2
GIB = 1024**3


class _FallbackNaiveCache:
    """Minimal pure-Python `NaiveCache` fallback used only when offline tests inject a stub pipeline."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.key_cache: dict[int, Any] = {lidx: None for lidx in range(self.num_layers)}
        self.value_cache: dict[int, Any] = {lidx: None for lidx in range(self.num_layers)}
        self.key_values_lens: list[int] | None = None


def apply_vllm_omni_mm_limit() -> None:
    from vllm_omni.model_executor.models.bagel.bagel import OmniBagelProcessingInfo

    max_images = int(os.environ.get("MORPHSERVE_MAX_IMAGE_ITEMS", "16"))
    if max_images < 1:
        raise ValueError("MORPHSERVE_MAX_IMAGE_ITEMS must be positive")

    def get_supported_mm_limits(self: Any) -> dict[str, int]:  # noqa: ARG001
        return {"image": max_images, "img2img": 1}

    OmniBagelProcessingInfo.get_supported_mm_limits = get_supported_mm_limits
    print(json.dumps({"morphserve_bagel_mm_adapter": True, "supported_mm_limits": {"image": max_images, "img2img": 1}}), flush=True)


def _patch_vllm_omni_bagel_vit(pipeline: Any) -> None:
    """Fix upstream `vllm-omni 0.30.0` `BagelPipeline` ViT patchify (`nhwpqc`) and missing `post_layernorm`."""
    import torch

    try:
        import vllm_omni.diffusion.models.bagel.bagel_transformer as bt
    except ImportError:
        bt = None

    if bt is not None and not getattr(bt, "_morphserve_patchify_pqc_patched", False):
        def _bagel_patchify_pqc(imgs: Any, p: int) -> Any:
            is_batch = imgs.ndim == 4
            if not is_batch:
                imgs = imgs.unsqueeze(0)
            x = imgs.reshape(imgs.shape[0], 3, imgs.shape[2] // p, p, imgs.shape[3] // p, p)
            x = torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], -1, 3 * p * p)
            return x if is_batch else x.squeeze(0)

        bt.patchify = _bagel_patchify_pqc
        bt._morphserve_patchify_pqc_patched = True

    bagel = getattr(pipeline, "bagel", None)
    vit_model = getattr(bagel, "vit_model", None) if bagel is not None else None
    post_ln = getattr(getattr(vit_model, "vision_model", None), "post_layernorm", None) if vit_model is not None else None
    if vit_model is not None and post_ln is not None and not getattr(vit_model, "_morphserve_post_ln_patched", False):
        orig_fwd = vit_model.forward
        vit_model.forward = lambda *args, **kwargs: post_ln(orig_fwd(*args, **kwargs))
        vit_model._morphserve_post_ln_patched = True


def load_bagel_pipeline(model_dir: Path, device_index: int = 0) -> Any:
    """Canonical BAGEL-7B-MoT single-GPU `vllm_omni` pipeline loader."""
    import torch

    device = torch.device(f"cuda:{device_index}")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    from vllm.config import set_current_vllm_config
    from vllm.config.load import LoadConfig
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.platforms import current_omni_platform

    current_omni_platform.set_device(device)
    od_config = OmniDiffusionConfig(
        model=str(model_dir),
        model_class_name="BagelPipeline",
        dtype=torch.bfloat16,
        num_gpus=1,
        distributed_executor_backend="uni",
        trust_remote_code=True,
        enforce_eager=True,
    )
    vllm_config = create_diffusion_vllm_config(device, od_config)
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    with set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config), set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file:///tmp/morphserve-bagel-{os.getpid()}-{time.time_ns()}",
            local_rank=device_index,
        )
        current_omni_platform.set_device(device)
        pc = od_config.parallel_config
        initialize_model_parallel(
            data_parallel_size=pc.data_parallel_size,
            cfg_parallel_size=pc.cfg_parallel_size,
            sequence_parallel_size=pc.sequence_parallel_size,
            ulysses_degree=pc.ulysses_degree,
            ring_degree=pc.ring_degree,
            allgather_degree=pc.allgather_degree,
            tensor_parallel_size=pc.tensor_parallel_size,
            pipeline_parallel_size=pc.pipeline_parallel_size,
            fully_shard_degree=pc.hsdp_shard_size if pc.use_hsdp else 1,
            enable_expert_parallel=pc.enable_expert_parallel,
            use_hsdp=pc.use_hsdp,
        )
        pipeline = loader.load_model(load_device=f"cuda:{device_index}")
    _patch_vllm_omni_bagel_vit(pipeline)
    pipeline.eval()
    return pipeline


def _tensor_logical_bytes(t: Any) -> int:
    return int(t.numel() * t.element_size()) if t is not None else 0


def _cache_is_swapped(pkv: Any) -> bool:
    return bool(pkv is not None and getattr(pkv, "is_swapped", False))


def _cache_seq_len(pkv: Any, layer_idx: int = 0) -> int:
    if pkv is None:
        return 0
    if callable(getattr(pkv, "peek_seq_len", None)):
        return int(pkv.peek_seq_len(layer_idx))
    kc = pkv.key_cache
    k = dict.get(kc, layer_idx) if isinstance(kc, dict) else kc[layer_idx]
    return int(k.shape[0]) if k is not None else 0


def _peek_layer_kv(pkv: Any, layer_idx: int) -> tuple[Any | None, Any | None]:
    if pkv is None:
        return None, None
    if callable(getattr(pkv, "peek_layer_kv", None)):
        return pkv.peek_layer_kv(layer_idx)
    kc, vc = pkv.key_cache, pkv.value_cache
    return (
        dict.get(kc, layer_idx) if isinstance(kc, dict) else kc[layer_idx],
        dict.get(vc, layer_idx) if isinstance(vc, dict) else vc[layer_idx],
    )


def _truncate_bagel_cache(pkv: Any, target_seq_len: int) -> None:
    """Roll back a partially updated `NaiveCache` or `VmmNaiveCache` so all layers match `target_seq_len`."""
    if pkv is None:
        return
    if callable(getattr(pkv, "truncate", None)):
        pkv.truncate(target_seq_len)
        return
    target = max(0, int(target_seq_len))
    for lidx in range(int(pkv.num_layers)):
        k, v = _peek_layer_kv(pkv, lidx)
        if target == 0:
            pkv.key_cache[lidx] = None
            pkv.value_cache[lidx] = None
            continue
        for cache_map, ten in ((pkv.key_cache, k), (pkv.value_cache, v)):
            if ten is not None and int(ten.shape[0]) > target:
                sl = ten[:target]
                try:
                    cache_map[lidx] = sl.clone() if hasattr(sl, "clone") else sl
                except BaseException:
                    cache_map[lidx] = sl


def _close_ctx_vmm_if_any(ctx: dict[str, Any] | None, *, stream_ptr: int | None = None) -> None:
    pkv = ctx.get("past_key_values") if ctx is not None else None
    if pkv is None or not hasattr(pkv, "close"):
        return
    if stream_ptr is not None:
        try:
            pkv.close(stream_ptr=stream_ptr)
            return
        except TypeError:
            pass
    pkv.close()


def _dedup_pkv_bytes(pkv: Any, seen: dict[int, int]) -> None:
    for lidx in range(int(pkv.num_layers)):
        for t in _peek_layer_kv(pkv, lidx):
            if t is not None and hasattr(t, "data_ptr"):
                ptr = int(t.data_ptr())
                seen[ptr] = max(seen.get(ptr, 0), _tensor_logical_bytes(t))


def bagel_ctx_nbytes(ctx: dict[str, Any] | None) -> int:
    """Compute deduplicated logical GPU bytes occupied by one BAGEL KV context without swapping in."""
    pkv = ctx.get("past_key_values") if ctx is not None else None
    if pkv is None:
        return 0
    if callable(getattr(pkv, "logical_bytes", None)):
        return int(pkv.logical_bytes())
    if _cache_is_swapped(pkv):
        return int(getattr(pkv, "swapped_bytes", 0))
    seen: dict[int, int] = {}
    _dedup_pkv_bytes(pkv, seen)
    return sum(seen.values())


def pack_bagel_kv_context(ctx: dict[str, Any], device: Any = None, *, pin_memory: bool = False) -> tuple[dict[str, Any], Any]:
    """Single canonical BAGEL KV serializer for both wire shipping and pinned-host swap."""
    import torch

    pkv = ctx["past_key_values"]
    num_layers = int(pkv.num_layers)
    get_k = pkv.key_cache.get if isinstance(pkv.key_cache, dict) else (lambda i: pkv.key_cache[i])
    get_v = pkv.value_cache.get if isinstance(pkv.value_cache, dict) else (lambda i: pkv.value_cache[i])
    if device is None:
        sample_k = next((get_k(i) for i in range(num_layers) if get_k(i) is not None), None)
        device = sample_k.device if sample_k is not None else torch.device(f"cuda:{torch.cuda.current_device()}")

    to_cpu = str(device) == "cpu" or getattr(device, "type", None) == "cpu"
    layer_specs: list[list[Any] | None] = []
    tensors: list[Any] = []
    total_bytes, any_cuda, cuda_dev = 0, False, None

    for lidx in range(num_layers):
        k, v = get_k(lidx), get_v(lidx)
        if k is None or v is None:
            layer_specs.append(None)
            continue
        layer_specs.append([list(k.shape), list(v.shape), str(k.dtype).replace("torch.", "")])
        tensors.extend((k, v))
        total_bytes += _tensor_logical_bytes(k) + _tensor_logical_bytes(v)
        if torch.is_tensor(k) and k.is_cuda:
            any_cuda, cuda_dev = True, k.device

    if to_cpu:
        use_pin = bool(pin_memory) and torch.cuda.is_available() and any_cuda
        flat = torch.empty((total_bytes,), dtype=torch.uint8, device="cpu", pin_memory=use_pin)
    else:
        use_pin = False
        flat = torch.empty((total_bytes,), dtype=torch.uint8, device=torch.device(device))

    cursor, target_dev = 0, None if to_cpu else torch.device(device)
    for t in tensors:
        src = t.detach()
        if target_dev is not None and src.device != target_dev:
            src = src.to(target_dev)
        src_u8 = src.contiguous().view(torch.uint8).reshape(-1)
        nb = int(src_u8.numel())
        if nb > 0:
            flat[cursor : cursor + nb].copy_(src_u8, non_blocking=use_pin)
            cursor += nb
    if to_cpu and any_cuda and cuda_dev is not None:
        torch.cuda.current_stream(cuda_dev).synchronize()

    meta = {
        "num_layers": num_layers,
        "kv_lens": list(ctx["kv_lens"]),
        "ropes": list(ctx["ropes"]),
        "total_bytes": int(flat.numel()),
        "layers": layer_specs,
    }
    return meta, flat


def unpack_bagel_kv_context(
    meta: dict[str, Any],
    flat_u8: Any,
    cache_factory: Callable[[int], Any],
    *,
    device: Any | None = None,
) -> dict[str, Any]:
    """Single canonical BAGEL KV deserializer for both wire shipping and pinned-host restore."""
    import torch

    pkv = cache_factory(int(meta["num_layers"]))
    is_vmm_cache = getattr(pkv, "vmm", None) is not None
    dst_device = device if device is not None else flat_u8.device
    need_copy_to_dst = str(dst_device) != str(flat_u8.device)
    is_cuda_dst = str(dst_device).startswith("cuda") and torch.cuda.is_available()
    non_block = bool(need_copy_to_dst and is_cuda_dst and flat_u8.is_pinned())

    off = 0
    for lidx, spec in enumerate(meta["layers"]):
        if spec is None:
            continue
        k_shape, v_shape, dt_name = spec
        dtype = getattr(torch, dt_name)
        elem_sz = int(torch.empty((), dtype=dtype).element_size())
        for cache_map, shp in ((pkv.key_cache, k_shape), (pkv.value_cache, v_shape)):
            nb = int(torch.Size(shp).numel() * elem_sz)
            sl = flat_u8[off : off + nb]
            off += nb
            if need_copy_to_dst:
                dst = torch.empty(shp, dtype=dtype, device=dst_device)
                dst.view(torch.uint8).reshape(-1).copy_(sl, non_blocking=non_block)
                cache_map[lidx] = dst
            elif is_vmm_cache:
                cache_map[lidx] = sl.view(dtype).reshape(shp)
            else:
                cache_map[lidx] = sl.view(dtype).reshape(shp).clone()

    if need_copy_to_dst and is_cuda_dst:
        torch.cuda.current_stream(dst_device).synchronize()
    return {"kv_lens": list(meta["kv_lens"]), "ropes": list(meta["ropes"]), "past_key_values": pkv}


@dataclass
class PendingDitDeferral:
    """Unified deferred DiT turn / VAE prefill state executed right before `EXEC_DIT`."""

    turn_cmd: dict[str, Any] | None = None
    vae_paths: list[str] = field(default_factory=list)
    vae_u8: bool = False
    vae_pil: bool = False

    @property
    def is_empty(self) -> bool:
        return self.turn_cmd is None and not self.vae_paths and not self.vae_u8 and not self.vae_pil

    def copy(self) -> "PendingDitDeferral":
        return PendingDitDeferral(
            turn_cmd=dict(self.turn_cmd) if self.turn_cmd is not None else None,
            vae_paths=list(self.vae_paths),
            vae_u8=self.vae_u8,
            vae_pil=self.vae_pil,
        )

    def to_meta(self) -> dict[str, Any]:
        return {
            "pending_dit_turn": dict(self.turn_cmd) if self.turn_cmd is not None else None,
            "pending_vae_paths": list(self.vae_paths),
            "pending_vae_u8": self.vae_u8,
            "pending_vae_pil": self.vae_pil,
        }

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "PendingDitDeferral | None":
        obj = cls(
            turn_cmd=dict(meta["pending_dit_turn"]) if meta.get("pending_dit_turn") is not None else None,
            vae_paths=[str(p) for p in (meta.get("pending_vae_paths") or [])],
            vae_u8=bool(meta.get("pending_vae_u8", False)),
            vae_pil=bool(meta.get("pending_vae_pil", False)),
        )
        return None if obj.is_empty else obj


@dataclass
class SpeculativeLoopbackCache:
    """Innovation 3: Think-time read-only precomputed VAE latent + ViT features for `session.last_img_u8` (`HOLD-6` exact)."""

    img_obj_id: int
    img_shape: tuple[int, ...]
    expected_rope0: int
    vae_base_input: dict[str, Any] | None = None
    vae_latent: Any = None
    vae_num_tokens: int = 0
    vit_base_input: dict[str, Any] | None = None
    vit_features: Any = None
    vit_num_tokens: int = 0
    created_s: float = 0.0

    def matches_image(self, img_u8: Any) -> bool:
        return img_u8 is not None and id(img_u8) == self.img_obj_id and tuple(int(d) for d in getattr(img_u8, "shape", ())) == self.img_shape

    def matches_vae(self, img_u8: Any, rope0: int) -> bool:
        return self.matches_image(img_u8) and self.vae_base_input is not None and self.vae_latent is not None and int(rope0) == self.expected_rope0

    def matches_vit(self, img_u8: Any) -> bool:
        return self.matches_image(img_u8) and self.vit_base_input is not None

    def approx_bytes(self) -> int:
        total = _tensor_logical_bytes(self.vae_latent) + _tensor_logical_bytes(self.vit_features)
        for d in (self.vae_base_input, self.vit_base_input):
            if isinstance(d, dict):
                total += sum(_tensor_logical_bytes(v) for v in d.values() if hasattr(v, "numel") and hasattr(v, "element_size"))
        return total


class _CachedVaeEncodeProxy:
    """One-shot VAE proxy returning a precomputed read-only latent from `.encode()`."""

    def __init__(self, real_vae: Any, cached_latent: Any) -> None:
        self._real_vae, self._cached_latent, self._consumed = real_vae, cached_latent, False

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        if not self._consumed:
            self._consumed = True
            return self._cached_latent
        return self._real_vae.encode(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_vae, name)


@contextmanager
def _one_shot_vit_cache(vit_model: Any, cached_features: Any):
    """Serve cached `vit_model` output for one forward call and always restore `forward`."""
    orig_fwd, consumed = vit_model.forward, False

    def _cached_fwd(*args: Any, **kwargs: Any) -> Any:
        nonlocal consumed
        if not consumed:
            consumed = True
            return cached_features
        return orig_fwd(*args, **kwargs)

    vit_model.forward = _cached_fwd
    try:
        yield
    finally:
        vit_model.forward = orig_fwd


class BagelSessionContext:
    """Typed `SessionContext` for `BAGEL-7B-MoT` (`tight_mot`) with atomic OOM rollback, CoW lifecycle & unified swap."""

    def __init__(
        self,
        main_ctx: dict[str, Any] | None,
        *,
        cfg_text_ctx: dict[str, Any] | None = None,
        cfg_img_ctx: dict[str, Any] | None = None,
        cfg_text_prefix_len: int = 0,
        pending_deferral: PendingDitDeferral | None = None,
        pending_vae_only_paths: list[str] | None = None,
        last_img_u8: Any = None,
        last_img_pil: Any = None,
        replay_events: list[dict[str, Any]] | None = None,
        last_dit_cfg_split_idx: int = -1,
        last_dit_prompt: str | None = None,
    ) -> None:
        self.main_ctx = main_ctx
        self.cfg_text_ctx = cfg_text_ctx
        self.cfg_img_ctx = cfg_img_ctx
        self.cfg_text_prefix_len = int(cfg_text_prefix_len)
        self.pending_deferral = None if (pending_deferral is None or pending_deferral.is_empty) else pending_deferral
        self.pending_vae_only_paths = [str(p) for p in (pending_vae_only_paths or [])]
        self.last_img_u8 = last_img_u8
        self.last_img_pil = last_img_pil
        self._swapped_host_bundle: dict[str, Any] | None = None
        self.replay_events: list[dict[str, Any]] = list(replay_events or [])
        self.is_dropped_for_recompute = False
        self._recompute_dropped_bytes = 0
        self._dropped_cfg_snapshot: dict[str, Any] | None = None
        self._last_dit_cfg_split_idx = int(last_dit_cfg_split_idx)
        self._last_dit_prompt = last_dit_prompt
        self.speculative_loopback: SpeculativeLoopbackCache | None = None

    def clear_speculative_loopback(self) -> int:
        """Drop any read-only speculative VAE/ViT feature cache at zero KV cost."""
        cache = self.speculative_loopback
        if cache is None:
            return 0
        freed = cache.approx_bytes()
        self.speculative_loopback = None
        return freed

    @property
    def main_pkv(self) -> Any | None:
        return self.main_ctx.get("past_key_values") if self.main_ctx is not None else None

    @property
    def main_session_id(self) -> int:
        pkv = self.main_pkv
        return int(getattr(pkv, "session_id", 0)) if pkv is not None else 0

    @property
    def is_swapped(self) -> bool:
        return self._swapped_host_bundle is not None or _cache_is_swapped(self.main_pkv)

    @property
    def has_pending_deferral(self) -> bool:
        return self.pending_deferral is not None and not self.pending_deferral.is_empty

    def ensure_deferral(self) -> PendingDitDeferral:
        if self.pending_deferral is None:
            self.pending_deferral = PendingDitDeferral()
        return self.pending_deferral

    def main_seq_len(self) -> int:
        return _cache_seq_len(self.main_pkv, 0)

    def has_live_main_kv(self) -> bool:
        if self.is_dropped_for_recompute or self._swapped_host_bundle is not None or self.main_pkv is None:
            return False
        pkv = self.main_pkv
        if isinstance(pkv, VmmNaiveCache) or bool(getattr(pkv, "uses_vmm_backing", False)):
            mapped_attr = getattr(pkv, "mapped_bytes", None)
            if mapped_attr is not None:
                return (int(mapped_attr()) if callable(mapped_attr) else int(mapped_attr)) > 0
        return (not self.is_swapped) and self.main_seq_len() > 0

    def mark_active(self) -> None:
        if self.main_pkv is not None and callable(getattr(self.main_pkv, "mark_active", None)):
            self.main_pkv.mark_active()

    def mark_thinking(self, *, trigger_watermark_check: bool = False) -> None:
        if self.main_pkv is not None and callable(getattr(self.main_pkv, "mark_thinking", None)):
            self.main_pkv.mark_thinking(trigger_watermark_check=trigger_watermark_check)

    def drop_cfg_branches(self, *, stream_ptr: int | None = None) -> None:
        _close_ctx_vmm_if_any(self.cfg_text_ctx, stream_ptr=stream_ptr)
        _close_ctx_vmm_if_any(self.cfg_img_ctx, stream_ptr=stream_ptr)
        self.cfg_text_ctx = self.cfg_img_ctx = None
        self.cfg_text_prefix_len = 0

    def rollback_main_kv(self, target_seq_len: int) -> None:
        if self.main_ctx is not None:
            _truncate_bagel_cache(self.main_ctx.get("past_key_values"), target_seq_len)

    @contextmanager
    def atomic_kv_update(self, *, preserve_existing_cfg: bool = False):
        """Snapshot main KV lengths, CFG branches, and deferral state; roll back atomically on any exception."""
        orig_seq_len = self.main_seq_len()
        orig_kv_lens = list(self.main_ctx["kv_lens"]) if self.main_ctx is not None else [0]
        orig_ropes = list(self.main_ctx["ropes"]) if self.main_ctx is not None else [0]
        orig_cfg_text = self.cfg_text_ctx if preserve_existing_cfg else None
        orig_cfg_img = self.cfg_img_ctx if preserve_existing_cfg else None
        orig_prefix_len = self.cfg_text_prefix_len if preserve_existing_cfg else 0
        orig_ct_pkv = orig_cfg_text.get("past_key_values") if orig_cfg_text is not None else None
        orig_ct_len = _cache_seq_len(orig_ct_pkv, 0) if orig_ct_pkv is not None else 0
        orig_ct_cow = bool(orig_ct_pkv is not None and orig_ct_len > 0 and int(getattr(orig_ct_pkv, "_cow_shared_prefix_len", 0) or 0) == orig_ct_len)
        orig_ct_kv_lens = list(orig_cfg_text["kv_lens"]) if orig_cfg_text is not None else []
        orig_ct_ropes = list(orig_cfg_text["ropes"]) if orig_cfg_text is not None else []
        orig_deferral = self.pending_deferral.copy() if self.pending_deferral is not None else None
        orig_vae_only = list(self.pending_vae_only_paths)
        orig_replay_len = len(self.replay_events)
        orig_split_idx, orig_dit_prompt = self._last_dit_cfg_split_idx, self._last_dit_prompt
        try:
            yield self
        except BaseException:
            if self.main_ctx is not None:
                _truncate_bagel_cache(self.main_ctx.get("past_key_values"), orig_seq_len)
                self.main_ctx["kv_lens"], self.main_ctx["ropes"] = orig_kv_lens, orig_ropes
            if preserve_existing_cfg:
                self.cfg_text_ctx, self.cfg_img_ctx, self.cfg_text_prefix_len = orig_cfg_text, orig_cfg_img, orig_prefix_len
                if orig_cfg_text is not None:
                    rebound_cow = False
                    if orig_ct_cow and self.main_pkv is not None and orig_ct_pkv is not None and orig_ct_len <= orig_seq_len:
                        k_c0, _ = _peek_layer_kv(orig_ct_pkv, 0)
                        if k_c0 is not None and int(k_c0.shape[0]) > orig_ct_len:
                            orig_ct_pkv.key_cache[0] = k_c0[:orig_ct_len]
                        rebound_cow = rebind_cow_prefix(self.main_pkv, orig_ct_pkv, prefix_len=orig_ct_len) == orig_ct_len
                    if not rebound_cow:
                        _truncate_bagel_cache(orig_ct_pkv, orig_ct_len)
                    orig_cfg_text["kv_lens"], orig_cfg_text["ropes"] = orig_ct_kv_lens, orig_ct_ropes
            else:
                self.drop_cfg_branches()
            self.pending_deferral, self.pending_vae_only_paths = orig_deferral, orig_vae_only
            del self.replay_events[orig_replay_len:]
            self._last_dit_cfg_split_idx, self._last_dit_prompt = orig_split_idx, orig_dit_prompt
            raise

    def _fork_from_main(self, aux_cache_factory: Callable[[int], Any], *, use_cow: bool) -> tuple[dict[str, Any] | None, int]:
        assert self.main_ctx is not None
        cur_len = self.main_seq_len()
        if cur_len <= 0:
            return None, 0
        forked = cow_fork_context(
            self.main_ctx,
            prefix_len=cur_len,
            cache_factory=aux_cache_factory,
            ropes=self.main_ctx["ropes"],
            kv_lens=self.main_ctx["kv_lens"],
            clone_slices=(not use_cow),
        )
        return forked, cur_len

    def fork_cfg_text(self, aux_cache_factory: Callable[[int], Any], *, use_cow: bool) -> int:
        self.cfg_text_ctx, self.cfg_text_prefix_len = self._fork_from_main(aux_cache_factory, use_cow=use_cow)
        return self.cfg_text_prefix_len

    def fork_cfg_img_from_main(self, aux_cache_factory: Callable[[int], Any], *, use_cow: bool) -> None:
        self.cfg_img_ctx, _ = self._fork_from_main(aux_cache_factory, use_cow=use_cow)

    def rebind_cow_branches(self, *, use_cow: bool) -> None:
        if not use_cow or self.main_pkv is None:
            return
        if self.cfg_text_ctx is not None and self.cfg_text_ctx.get("past_key_values") is not None:
            rebind_cow_prefix(self.main_pkv, self.cfg_text_ctx["past_key_values"])
        if self.cfg_img_ctx is not None and self.cfg_img_ctx.get("past_key_values") is not None and self.cfg_text_prefix_len == 0:
            rebind_cow_prefix(self.main_pkv, self.cfg_img_ctx["past_key_values"])

    def logical_bytes(self) -> int:
        if self.is_dropped_for_recompute:
            return int(self._recompute_dropped_bytes)
        if self._swapped_host_bundle is not None:
            return int(self._swapped_host_bundle["total_bytes"])
        swapped_vmm_b, seen = 0, {}
        for ctx in (self.main_ctx, self.cfg_text_ctx, self.cfg_img_ctx):
            pkv = ctx.get("past_key_values") if ctx is not None else None
            if pkv is None:
                continue
            if _cache_is_swapped(pkv):
                swapped_vmm_b += int(getattr(pkv, "swapped_bytes", 0))
            else:
                _dedup_pkv_bytes(pkv, seen)
        return swapped_vmm_b + sum(seen.values()) + _tensor_logical_bytes(self.last_img_u8)

    def swap_out(self, *, vmm: Any = None, use_cow: bool = True, pin_memory: bool | None = None) -> tuple[int, bool]:
        if self._swapped_host_bundle is not None or self.main_ctx is None or self.main_pkv is None:
            return 0, False
        self.clear_speculative_loopback()
        pkv = self.main_pkv
        if vmm is not None and isinstance(pkv, VmmNaiveCache) and self.cfg_img_ctx is None and (self.cfg_text_ctx is None or use_cow):
            mapped_attr = getattr(pkv, "mapped_bytes", None)
            if mapped_attr is not None:
                if (int(mapped_attr()) if callable(mapped_attr) else int(mapped_attr)) <= 0:
                    return 0, False
            elif self.is_swapped:
                return 0, False
            reclaimed = int(pkv.swap_out_async())
            if callable(getattr(vmm, "flush_kv_swaps", None)):
                vmm.flush_kv_swaps()
            if self.last_img_u8 is not None and getattr(self.last_img_u8, "is_cuda", False):
                self.last_img_u8 = self.last_img_u8.detach().cpu()
            return reclaimed, False

        if self.is_swapped:
            return 0, False

        import torch

        cfg_text_seq = _cache_seq_len(self.cfg_text_ctx["past_key_values"], 0) if self.cfg_text_ctx is not None else 0
        has_cfg_text = cfg_text_seq > 0
        cfg_text_is_prefix_only = bool(has_cfg_text and self.cfg_text_prefix_len > 0 and cfg_text_seq == self.cfg_text_prefix_len)
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        branches: dict[str, tuple[dict[str, Any], Any]] = {}
        total_bytes = 0
        for name, bctx in (
            ("main_ctx", self.main_ctx),
            ("cfg_text_ctx", self.cfg_text_ctx if (has_cfg_text and not cfg_text_is_prefix_only) else None),
            ("cfg_img_ctx", self.cfg_img_ctx if (self.cfg_img_ctx is not None and _cache_seq_len(self.cfg_img_ctx.get("past_key_values"), 0) > 0) else None),
        ):
            if bctx is not None:
                bm, bf = pack_bagel_kv_context(bctx, device="cpu", pin_memory=use_pin)
                branches[name] = (bm, bf)
                total_bytes += int(bm["total_bytes"])

        bundle = {
            "total_bytes": total_bytes,
            "branches": branches,
            "cfg_text_is_prefix_only": cfg_text_is_prefix_only,
            "cfg_text_prefix_len": self.cfg_text_prefix_len,
            "cfg_text_ropes": list(self.cfg_text_ctx["ropes"]) if (has_cfg_text and self.cfg_text_ctx is not None) else None,
            "cfg_text_kv_lens": list(self.cfg_text_ctx["kv_lens"]) if (has_cfg_text and self.cfg_text_ctx is not None) else None,
        }
        self.drop_cfg_branches()
        _close_ctx_vmm_if_any(self.main_ctx)
        self.main_ctx = None
        if self.last_img_u8 is not None and getattr(self.last_img_u8, "is_cuda", False):
            self.last_img_u8 = self.last_img_u8.detach().cpu()
        self._swapped_host_bundle = bundle
        return total_bytes, True

    def drop_for_recompute(self, *, device: Any = None) -> int:
        """Drop live GPU KV tensors completely (`kv_eviction_mode='recompute'`), keeping only lightweight replay history."""
        if self.is_dropped_for_recompute or self.is_swapped or self.main_ctx is None:
            return 0
        self.clear_speculative_loopback()
        import torch

        freed = self.logical_bytes()
        self._dropped_cfg_snapshot = (
            {"split_idx": int(self._last_dit_cfg_split_idx), "prompt": self._last_dit_prompt}
            if (self.cfg_text_ctx is not None or self.cfg_img_ctx is not None)
            else None
        )
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                stream = (
                    torch.cuda.current_stream(device)
                    if (device is not None and getattr(device, "type", "cuda") == "cuda")
                    else torch.cuda.current_stream()
                )
                stream.synchronize()
            except Exception:
                pass
        self.drop_cfg_branches()
        _close_ctx_vmm_if_any(self.main_ctx)
        self.main_ctx = None
        if self.last_img_u8 is not None and torch.is_tensor(self.last_img_u8) and self.last_img_u8.is_cuda:
            self.last_img_u8 = self.last_img_u8.detach().cpu()
        self.is_dropped_for_recompute = True
        self._recompute_dropped_bytes = int(freed)
        return int(freed)

    def ensure_resident(
        self,
        *,
        device: Any,
        main_cache_factory: Callable[[int], Any],
        aux_cache_factory: Callable[[int], Any],
        use_cow_rebind: bool,
        vmm: Any = None,
    ) -> tuple[int, bool]:
        bundle = self._swapped_host_bundle
        if bundle is not None:
            branches = bundle["branches"]
            main_ctx = unpack_bagel_kv_context(*branches["main_ctx"], main_cache_factory, device=device)
            prefix_len = int(bundle.get("cfg_text_prefix_len", 0))
            cfg_text_ctx = None
            if "cfg_text_ctx" in branches:
                cfg_text_ctx = unpack_bagel_kv_context(*branches["cfg_text_ctx"], aux_cache_factory, device=device)
                if use_cow_rebind:
                    rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])
            elif bundle.get("cfg_text_is_prefix_only") and prefix_len > 0:
                cfg_text_ctx = cow_fork_context(
                    main_ctx,
                    prefix_len=prefix_len,
                    cache_factory=aux_cache_factory,
                    ropes=bundle.get("cfg_text_ropes"),
                    kv_lens=bundle.get("cfg_text_kv_lens"),
                    clone_slices=(not use_cow_rebind),
                )
            cfg_img_ctx = unpack_bagel_kv_context(*branches["cfg_img_ctx"], aux_cache_factory, device=device) if "cfg_img_ctx" in branches else None
            self.main_ctx, self.cfg_text_ctx, self.cfg_img_ctx = main_ctx, cfg_text_ctx, cfg_img_ctx
            self.cfg_text_prefix_len = prefix_len
            self._swapped_host_bundle = None
            return int(bundle["total_bytes"]), True

        pkv = self.main_pkv
        if pkv is not None and _cache_is_swapped(pkv):
            pkv.ensure_resident()
            if vmm is not None and callable(getattr(vmm, "flush_kv_swaps", None)):
                vmm.flush_kv_swaps()
        return 0, False

    def close(self, *, stream_ptr: int | None = None) -> int:
        released_host_b = int(self._swapped_host_bundle["total_bytes"]) if self._swapped_host_bundle is not None else 0
        self._swapped_host_bundle = None
        self.drop_cfg_branches(stream_ptr=stream_ptr)
        _close_ctx_vmm_if_any(self.main_ctx, stream_ptr=stream_ptr)
        self.main_ctx = self.pending_deferral = self._dropped_cfg_snapshot = self.last_img_u8 = self.last_img_pil = None
        self.clear_speculative_loopback()
        self.pending_vae_only_paths.clear()
        self.replay_events.clear()
        self.is_dropped_for_recompute = False
        self._recompute_dropped_bytes = 0
        return released_host_b


def _copy_views_chunk(views: Sequence[Any], byte_offset: int, chunk: Any, *, to_chunk: bool) -> int:
    total = int(chunk.numel())
    if total <= 0:
        return 0
    cur_pos, done, end_off = 0, 0, int(byte_offset) + total
    for v in views:
        v_len = int(v.numel())
        v_end = cur_pos + v_len
        if v_end > byte_offset and cur_pos < end_off:
            lo, hi = max(0, int(byte_offset) - cur_pos), min(v_len, end_off - cur_pos)
            take = hi - lo
            if to_chunk:
                chunk[done : done + take].copy_(v[lo:hi], non_blocking=True)
            else:
                v[lo:hi].copy_(chunk[done : done + take], non_blocking=True)
            done += take
        cur_pos = v_end
        if cur_pos >= end_off:
            break
    return done


def copy_views_to_chunk(views: Sequence[Any], byte_offset: int, dst_chunk: Any) -> int:
    """Copy `dst_chunk.numel()` bytes starting at `byte_offset` across ordered flat uint8 `views` into `dst_chunk`."""
    return _copy_views_chunk(views, byte_offset, dst_chunk, to_chunk=True)


def copy_chunk_to_views(views: Sequence[Any], byte_offset: int, src_chunk: Any) -> int:
    """Scatter `src_chunk.numel()` bytes from `src_chunk` into ordered flat uint8 `views` starting at `byte_offset`."""
    return _copy_views_chunk(views, byte_offset, src_chunk, to_chunk=False)


def _collect_kv_context_views(
    ctx: dict[str, Any],
    target_dev: Any,
    *,
    allow_vmm_host_swapped: bool = False,
) -> tuple[dict[str, Any], list[Any]]:
    import torch

    pkv = ctx["past_key_values"]
    if callable(getattr(pkv, "flush_fast_ar_if_dirty", None)):
        pkv.flush_fast_ar_if_dirty()
    num_layers = int(getattr(pkv, "num_layers", len(pkv.key_cache)))
    if allow_vmm_host_swapped and callable(getattr(pkv, "collect_direct_stream_views", None)):
        direct = pkv.collect_direct_stream_views(target_dev)
        if direct is not None:
            layer_specs, views, total_bytes = direct
            return {
                "num_layers": num_layers,
                "kv_lens": list(ctx["kv_lens"]),
                "ropes": list(ctx["ropes"]),
                "total_bytes": int(total_bytes),
                "layers": layer_specs,
            }, views
        if getattr(pkv, "is_swapped", False):
            raise _NeedsMainThreadRecomputeError("vmm_direct_swapped_view_unavailable")
    if getattr(pkv, "is_swapped", False) and callable(getattr(pkv, "ensure_resident", None)):
        pkv.ensure_resident()
    use_raw = isinstance(pkv.key_cache, dict)
    get_k = (lambda i: dict.get(pkv.key_cache, i)) if use_raw else (lambda i: pkv.key_cache[i])
    get_v = (lambda i: dict.get(pkv.value_cache, i)) if use_raw else (lambda i: pkv.value_cache[i])

    layer_specs: list[list[Any] | None] = []
    views: list[Any] = []
    total_bytes = 0
    for lidx in range(num_layers):
        k, v = get_k(lidx), get_v(lidx)
        if k is None or v is None:
            layer_specs.append(None)
            continue
        layer_specs.append([list(k.shape), list(v.shape), str(k.dtype).replace("torch.", "")])
        for t in (k, v):
            src = t.detach()
            if src.device != target_dev:
                src = src.to(target_dev)
            u8 = (src if src.is_contiguous() else src.contiguous()).view(torch.uint8).reshape(-1)
            views.append(u8)
            total_bytes += int(u8.numel())
    return {
        "num_layers": num_layers,
        "kv_lens": list(ctx["kv_lens"]),
        "ropes": list(ctx["ropes"]),
        "total_bytes": int(total_bytes),
        "layers": layer_specs,
    }, views


def _encode_wire_replay_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not events:
        return []
    import base64
    import io
    from PIL import Image

    wire: list[dict[str, Any]] = []
    for ev in events:
        kind = str(ev.get("kind", ""))
        if kind == "text":
            wire.append({"kind": "text", "text": str(ev.get("text", ""))})
        elif kind == "image_path":
            wire.append({"kind": "image_path", "path": str(ev.get("path", "")), "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
        elif kind in ("image_cpu_u8", "image_pil"):
            pil = Image.fromarray(ev["tensor"].detach().cpu().numpy().transpose(1, 2, 0)) if (kind == "image_cpu_u8" and ev.get("tensor") is not None) else (ev["pil"].convert("RGB") if (kind == "image_pil" and ev.get("pil") is not None) else None)
            if pil is not None:
                buf = io.BytesIO()
                pil.save(buf, format="PNG")
                wire.append({"kind": "image_png_b64", "b64": base64.b64encode(buf.getvalue()).decode("ascii"), "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
    return wire


def _decode_wire_replay_events(meta: dict[str, Any]) -> list[dict[str, Any]]:
    raw = meta.get("replay_events")
    if not raw:
        return []
    import base64
    import io
    from PIL import Image

    out: list[dict[str, Any]] = []
    for ev in raw:
        kind = str(ev.get("kind", ""))
        if kind == "text":
            out.append({"kind": "text", "text": str(ev.get("text", ""))})
        elif kind == "image_path":
            out.append({"kind": "image_path", "path": str(ev.get("path", "")), "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
        elif kind == "image_png_b64" and ev.get("b64"):
            pil = Image.open(io.BytesIO(base64.b64decode(str(ev["b64"])))).convert("RGB")
            out.append({"kind": "image_pil", "pil": pil, "update_vae": bool(ev.get("update_vae", False)), "update_vit": bool(ev.get("update_vit", True))})
    return out


def collect_bagel_stream_views(
    session: BagelSessionContext,
    include_cfg_text_dup: bool,
    device: Any,
    *,
    allow_vmm_host_swapped: bool = False,
) -> tuple[dict[str, Any], list[Any]]:
    """Collect ordered flat uint8 views & wire metadata for `BagelSessionContext` with zero KV staging copies."""
    import numpy as np
    import torch

    assert session.main_ctx is not None
    target_dev = torch.device(device)
    cfg_text_ctx, cfg_img_ctx = session.cfg_text_ctx, session.cfg_img_ctx
    has_cfg_text = cfg_text_ctx is not None and _cache_seq_len(cfg_text_ctx.get("past_key_values"), 0) > 0
    defer_meta = session.pending_deferral.to_meta() if session.pending_deferral is not None else PendingDitDeferral().to_meta()

    named_items: list[tuple[str, dict[str, Any]]] = [("main", session.main_ctx)]
    if include_cfg_text_dup and has_cfg_text and cfg_text_ctx is not None:
        named_items.append(("cfg_text", cfg_text_ctx))
    if cfg_img_ctx is not None and _cache_seq_len(cfg_img_ctx.get("past_key_values"), 0) > 0:
        named_items.append(("cfg_img", cfg_img_ctx))

    sections: dict[str, Any] = {}
    all_views: list[Any] = []
    offset_bytes = 0
    for name, c in named_items:
        m, vs = _collect_kv_context_views(c, target_dev, allow_vmm_host_swapped=allow_vmm_host_swapped)
        nb = int(m["total_bytes"])
        sections[name] = {"meta": m, "offset": offset_bytes, "nbytes": nb}
        if nb > 0:
            all_views.extend(vs)
            offset_bytes += nb

    image_sections: dict[str, Any] = {}
    if session.last_img_u8 is not None and torch.is_tensor(session.last_img_u8):
        u8_c = session.last_img_u8.detach()
        if u8_c.device != target_dev or u8_c.dtype != torch.uint8 or not u8_c.is_contiguous():
            u8_c = u8_c.to(device=target_dev, dtype=torch.uint8).contiguous()
        nb = int(u8_c.numel())
        image_sections["last_img_u8"] = {"shape": list(u8_c.shape), "offset": offset_bytes, "nbytes": nb}
        if nb > 0:
            all_views.append(u8_c.reshape(-1))
            offset_bytes += nb
    elif session.last_img_pil is not None:
        arr = np.array(session.last_img_pil.convert("RGB"), dtype=np.uint8, copy=True)
        pil_u8 = torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device=target_dev, dtype=torch.uint8)
        nb = int(pil_u8.numel())
        image_sections["last_img_pil_u8"] = {"shape": list(pil_u8.shape), "offset": offset_bytes, "nbytes": nb}
        if nb > 0:
            all_views.append(pil_u8.reshape(-1))
            offset_bytes += nb

    replay_wire = _encode_wire_replay_events(session.replay_events)
    meta = {
        "total_bytes": int(offset_bytes),
        "logical_bytes": int(offset_bytes),
        "cfg_text_prefix_len": session.cfg_text_prefix_len,
        "cfg_text_ropes": list(cfg_text_ctx["ropes"]) if (has_cfg_text and cfg_text_ctx is not None) else None,
        "cfg_text_kv_lens": list(cfg_text_ctx["kv_lens"]) if (has_cfg_text and cfg_text_ctx is not None) else None,
        "include_cfg_text_dup": bool(include_cfg_text_dup),
        "pending_vae_only_paths": list(session.pending_vae_only_paths),
        **({"replay_events": replay_wire} if replay_wire else {}),
        **({"last_dit_cfg_split_idx": int(session._last_dit_cfg_split_idx)} if int(session._last_dit_cfg_split_idx) >= 0 else {}),
        **({"last_dit_prompt": str(session._last_dit_prompt)} if session._last_dit_prompt is not None else {}),
        **defer_meta,
        "sections": sections,
        "image_sections": image_sections,
    }
    return meta, all_views


def pack_bagel_multi_context(session: BagelSessionContext, include_cfg_text_dup: bool, device: Any) -> PackedTransferState:
    import torch

    meta, views = collect_bagel_stream_views(session, include_cfg_text_dup=include_cfg_text_dup, device=device)
    total_b = int(meta["total_bytes"])
    flat = torch.empty((total_b,), dtype=torch.uint8, device=torch.device(device))
    if total_b > 0:
        copy_views_to_chunk(views, 0, flat)
    return PackedTransferState(meta=meta, payload=flat, logical_bytes=total_b)


def _prealloc_kv_context_views(meta: dict[str, Any], cache_factory: Callable[[int], Any], device: Any) -> tuple[dict[str, Any], list[Any]]:
    import torch

    pkv = cache_factory(int(meta["num_layers"]))
    has_prealloc = callable(getattr(pkv, "prealloc_layer_tensor", None))
    target_dev = torch.device(device)
    views: list[Any] = []
    try:
        for lidx, spec in enumerate(meta["layers"]):
            if spec is None:
                continue
            k_shape, v_shape, dt_name = spec
            dtype = getattr(torch, dt_name)
            if has_prealloc:
                k_t = pkv.prealloc_layer_tensor("k", lidx, tuple(int(d) for d in k_shape), dtype)
                v_t = pkv.prealloc_layer_tensor("v", lidx, tuple(int(d) for d in v_shape), dtype)
            else:
                k_t = torch.empty(tuple(int(d) for d in k_shape), dtype=dtype, device=target_dev)
                v_t = torch.empty(tuple(int(d) for d in v_shape), dtype=dtype, device=target_dev)
                pkv.key_cache[lidx], pkv.value_cache[lidx] = k_t, v_t
            views.extend((k_t.view(torch.uint8).reshape(-1), v_t.view(torch.uint8).reshape(-1)))
    except BaseException:
        if callable(getattr(pkv, "close", None)):
            pkv.close()
        raise
    return {"kv_lens": list(meta["kv_lens"]), "ropes": list(meta["ropes"]), "past_key_values": pkv}, views


def prealloc_bagel_stream_recv(
    meta: dict[str, Any],
    main_cache_factory: Callable[[int], Any],
    aux_cache_factory: Callable[[int], Any],
    device: Any,
) -> tuple[dict[str, Any], list[Any]]:
    """Pre-map all destination KV & image tensors before chunked NCCL receive (zero allocations inside NCCL loop)."""
    import torch

    target_dev, sections = torch.device(device), meta["sections"]
    main_ctx = cfg_text_ctx = cfg_img_ctx = None
    all_views: list[Any] = []
    try:
        main_ctx, m_views = _prealloc_kv_context_views(sections["main"]["meta"], main_cache_factory, target_dev)
        if callable(getattr(main_ctx.get("past_key_values"), "mark_active", None)):
            main_ctx["past_key_values"].mark_active()
        all_views.extend(m_views)
        if "cfg_text" in sections:
            cfg_text_ctx, ct_views = _prealloc_kv_context_views(sections["cfg_text"]["meta"], aux_cache_factory, target_dev)
            all_views.extend(ct_views)
        if "cfg_img" in sections:
            cfg_img_ctx, ci_views = _prealloc_kv_context_views(sections["cfg_img"]["meta"], aux_cache_factory, target_dev)
            all_views.extend(ci_views)

        last_img_u8 = last_img_pil_u8 = None
        img_secs = meta.get("image_sections") or {}
        for key in ("last_img_u8", "last_img_pil_u8"):
            if key in img_secs:
                ten = torch.empty(tuple(int(d) for d in img_secs[key]["shape"]), dtype=torch.uint8, device=target_dev)
                if int(ten.numel()) > 0:
                    all_views.append(ten.reshape(-1))
                if key == "last_img_u8":
                    last_img_u8 = ten
                else:
                    last_img_pil_u8 = ten
                break
    except BaseException:
        for c in (main_ctx, cfg_text_ctx, cfg_img_ctx):
            _close_ctx_vmm_if_any(c)
        raise
    return {"main_ctx": main_ctx, "cfg_text_ctx": cfg_text_ctx, "cfg_img_ctx": cfg_img_ctx, "last_img_u8": last_img_u8, "last_img_pil_u8": last_img_pil_u8}, all_views


def finalize_bagel_stream_recv(
    partial: dict[str, Any],
    meta: dict[str, Any],
    aux_cache_factory: Callable[[int], Any],
    use_cow_rebind: bool,
) -> BagelSessionContext:
    """Finalize pre-allocated or unpacked tensors into a live `BagelSessionContext` restoring CoW branches & PIL state."""
    main_ctx, cfg_text_ctx, cfg_img_ctx = partial["main_ctx"], partial.get("cfg_text_ctx"), partial.get("cfg_img_ctx")
    prefix_len = int(meta.get("cfg_text_prefix_len", 0))
    if cfg_text_ctx is not None:
        if use_cow_rebind:
            rebind_cow_prefix(main_ctx["past_key_values"], cfg_text_ctx["past_key_values"])
    elif prefix_len > 0:
        cfg_text_ctx = cow_fork_context(
            main_ctx,
            prefix_len=prefix_len,
            cache_factory=aux_cache_factory,
            ropes=meta.get("cfg_text_ropes"),
            kv_lens=meta.get("cfg_text_kv_lens"),
            clone_slices=(not use_cow_rebind),
        )

    last_img_pil = None
    pil_u8 = partial.get("last_img_pil_u8")
    if pil_u8 is not None:
        from PIL import Image

        last_img_pil = Image.fromarray(pil_u8.detach().cpu().numpy().transpose(1, 2, 0))

    return BagelSessionContext(
        main_ctx=main_ctx,
        cfg_text_ctx=cfg_text_ctx,
        cfg_img_ctx=cfg_img_ctx,
        cfg_text_prefix_len=prefix_len,
        pending_deferral=PendingDitDeferral.from_meta(meta),
        pending_vae_only_paths=[str(p) for p in (meta.get("pending_vae_only_paths") or [])],
        last_img_u8=partial.get("last_img_u8"),
        last_img_pil=last_img_pil,
        replay_events=_decode_wire_replay_events(meta),
        last_dit_cfg_split_idx=int(meta.get("last_dit_cfg_split_idx", -1)),
        last_dit_prompt=(str(meta["last_dit_prompt"]) if meta.get("last_dit_prompt") is not None else None),
    )


def unpack_bagel_multi_context(
    meta: dict[str, Any],
    flat_u8: Any,
    main_cache_factory: Callable[[int], Any],
    aux_cache_factory: Callable[[int], Any],
    use_cow_rebind: bool,
) -> BagelSessionContext:
    """Unpack wire metadata + buffer into a `BagelSessionContext` restoring CoW prefix & loopback image state."""
    sections = meta["sections"]

    def _unpack_sec(name: str, factory: Callable[[int], Any]) -> dict[str, Any] | None:
        if name not in sections:
            return None
        s = sections[name]
        return unpack_bagel_kv_context(s["meta"], flat_u8[s["offset"] : s["offset"] + s["nbytes"]], factory)

    img_secs = meta.get("image_sections") or {}
    last_img_u8 = last_img_pil_u8 = None
    if "last_img_u8" in img_secs:
        isec = img_secs["last_img_u8"]
        last_img_u8 = flat_u8[int(isec["offset"]) : int(isec["offset"]) + int(isec["nbytes"])].reshape(isec["shape"]).clone()
    elif "last_img_pil_u8" in img_secs:
        isec = img_secs["last_img_pil_u8"]
        last_img_pil_u8 = flat_u8[int(isec["offset"]) : int(isec["offset"]) + int(isec["nbytes"])].reshape(isec["shape"])

    partial = {
        "main_ctx": _unpack_sec("main", main_cache_factory),
        "cfg_text_ctx": _unpack_sec("cfg_text", aux_cache_factory),
        "cfg_img_ctx": _unpack_sec("cfg_img", aux_cache_factory),
        "last_img_u8": last_img_u8,
        "last_img_pil_u8": last_img_pil_u8,
    }
    return finalize_bagel_stream_recv(partial, meta, aux_cache_factory, use_cow_rebind)


class _NeedsMainThreadRecomputeError(RuntimeError):
    """Raised by `prepare_stream_send` when a dropped/host-bundled context must be restored on the main GPU thread."""


class BagelCPTGAdapter(GpuCPTGAdapterMixin):
    """Production `BAGEL-7B-MoT` (`tight_mot`) adapter integrating `BagelSessionContext`, `VmmNaiveCache`, `LayerExpertPager` & `BagelExecutionInterceptor`."""

    architecture = "tight_mot"

    def __init__(
        self,
        rank: int,
        policy: Any,
        model_dir: Path | str | None = None,
        bench_root: Path | str | None = None,
        numa_node: int = 0,
        *,
        pipeline: Any | None = None,
        naive_cache_cls: type | None = None,
        device: Any | None = None,
        device_index: int | None = None,
    ) -> None:
        self.rank = int(rank)
        self.cuda_device_index = int(self.rank if device_index is None else device_index)
        self.policy = policy
        self.model_dir = Path(model_dir) if model_dir is not None else Path(".")
        self.bench_root = Path(bench_root) if bench_root is not None else Path(".")
        self.numa_node = int(numa_node)
        self.role = policy.role_of(self.rank)
        self._init_gpu_lifecycle_state()

        if naive_cache_cls is not None:
            self._naive_cache_cls = naive_cache_cls
        else:
            try:
                from vllm_omni.diffusion.models.bagel.bagel_transformer import NaiveCache

                self._naive_cache_cls = NaiveCache
            except ImportError:
                self._naive_cache_cls = getattr(pipeline, "naive_cache_cls", _FallbackNaiveCache)

        self.device = self._resolve_gpu_device(device, pipeline)

        if pipeline is not None:
            self.pipeline = pipeline
        else:
            import torch

            if self._is_cuda_device():
                from morphserve.engine.config import bagel_quota_cuda_reserve_mib

                torch.cuda.set_device(self.device)
                raw_frac = getattr(policy, "gpu_memory_fraction", None)
                load_frac: float | None = float(raw_frac) if raw_frac is not None else None
                raw_quota = getattr(policy, "gpu_memory_quota_mib", None)
                if raw_quota is not None and float(raw_quota) > 0.0:
                    _, total_drv = torch.cuda.mem_get_info(self.device)
                    total_dev_mib = float(total_drv) / float(MIB)
                    if total_dev_mib > 0.0:
                        res_mib = bagel_quota_cuda_reserve_mib(int(getattr(policy, "num_gpus", 1)), use_tripool_vmm=bool(getattr(policy, "use_tripool_vmm", False)))
                        q_frac = min(1.0, max(0.05, max(256.0, float(raw_quota) - res_mib) / total_dev_mib))
                        load_frac = q_frac if load_frac is None else min(load_frac, q_frac)
                if load_frac is not None:
                    torch.cuda.set_per_process_memory_fraction(float(load_frac), self.device)
            self.pipeline = load_bagel_pipeline(self.model_dir, device_index=self.cuda_device_index)

        lm_cfg = getattr(getattr(self.pipeline.bagel, "config", None), "llm_config", None)
        lm_mod = getattr(self.pipeline.bagel, "language_model", None)
        self.num_expert_layers = (
            int(lm_cfg.num_hidden_layers)
            if (lm_cfg is not None and hasattr(lm_cfg, "num_hidden_layers"))
            else (len(lm_mod.model.layers) if lm_mod is not None and hasattr(lm_mod, "model") else 0)
        )
        self.interceptor = (
            BagelExecutionInterceptor.for_pipeline(self.pipeline)
            if (lm_mod is not None and hasattr(lm_mod, "model"))
            else None
        )
        self.sched: UnifiedPreemptiveScheduler | None = None

        self._img_cache: dict[str, Any] = {}
        self._ctx_lock = threading.RLock()
        self._ctx_store: dict[str, BagelSessionContext] = {}
        self._active_ctx_pins: dict[str, int] = {}
        self._direct_swapped_stream_pins: dict[str, int] = {}
        self._ctx_last_used_s: dict[str, float] = {}
        self._kv_host_swap_outs = self._kv_host_swap_ins = self._kv_host_pinned_bytes = 0
        self._kv_recompute_evictions = self._kv_recompute_restores = 0
        self._kv_recompute_total_ms = 0.0
        self._spec_loopback_prewarms = self._spec_loopback_aborts = 0
        self._spec_loopback_vae_hits = self._spec_loopback_vit_hits = self._spec_loopback_evictions = 0
        self._calibrated_ar_step_ms: float | None = None
        self._calibrated_layer_ms_by_hw: dict[tuple[int, int], float] = {}
        self._naive_offload_held_ctx_ids: set[str] = set()
        self._pending_h2d_weight_ms: dict[str, float] = {}
        self._pending_vae_encode_ms: dict[str, float] = {}
        self._pending_loaded_layers: dict[str, int] = {}
        self._pending_h2d_weight_bytes: dict[str, int] = {}
        self._should_scope_vae_fn: Any = None
        self._release_drain_cb: Callable[[], int] | None = None

        if getattr(self.pipeline.bagel, "language_model", None) is not None:
            is_static_fission = policy.routing_mode in ("static_nccl_fission", "twostage_shm")
            gen_spec = ExpertPartitionSpec.for_bagel(
                self.pipeline,
                role="generation",
                super_handle_mib=policy.super_handle_mib,
                wrap_vae=policy.use_scoped_vae,
                vae_encode_restore="sync",
            )
            pager = self.bind_expert_partition(gen_spec, drop_for_fission=(is_static_fission and self.role == "und"))
            if pager is not None:
                self.interceptor.bind_pager(pager)
            if is_static_fission and self.role == "gen":
                self._drop_unused_gen_rank_modules()

    @property
    def total_mirror_bytes(self) -> int:
        return self.pager.total_mirror_bytes if self.pager is not None else 0

    def _drop_unused_gen_rank_modules(self) -> int:
        """Free AR/ViT-only weights (`vit_model`, `connector`, untied `lm_head`) on static-fission `gen` ranks."""
        import torch

        bagel = getattr(self.pipeline, "bagel", None)
        if bagel is None:
            return 0
        lm = getattr(bagel, "language_model", None)
        embed_w = getattr(getattr(getattr(lm, "model", None), "embed_tokens", None), "weight", None)
        embed_ptr = int(embed_w.data_ptr()) if (embed_w is not None and hasattr(embed_w, "data_ptr")) else None

        dropped_bytes, seen = 0, set()
        for mod in (getattr(bagel, "vit_model", None), getattr(bagel, "connector", None), getattr(lm, "lm_head", None)):
            if mod is None or not hasattr(mod, "parameters"):
                continue
            for p in mod.parameters():
                if id(p) in seen or p.numel() == 0 or (embed_ptr is not None and int(p.data_ptr()) == embed_ptr):
                    continue
                seen.add(id(p))
                dropped_bytes += int(p.numel() * p.element_size())
                p.data = torch.empty((0,), dtype=p.dtype, device=p.device)
        if dropped_bytes > 0 and self._is_cuda_device():
            gc.collect()
            torch.cuda.empty_cache()
        return dropped_bytes

    def attach_expert_mirror(self, shared_mirror: NumaMemfdMirror | None, populate: bool = True) -> None:
        if self.pager is None:
            return
        if shared_mirror is not None:
            self.pager.offload_to_shared_mirror(shared_mirror, populate=populate)
        else:
            self.pager.offload_to_host_mirror()

    def _main_cache_factory(self) -> Callable[[int], Any]:
        return (lambda n: VmmNaiveCache.create_for_bagel(self._naive_cache_cls, n, self.vmm)) if self.vmm is not None else (lambda n: self._naive_cache_cls(n))

    def _aux_cache_factory(self) -> Callable[[int], Any]:
        return lambda n: self._naive_cache_cls(n)

    def _new_main_ctx(self) -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": self._main_cache_factory()(self.num_expert_layers)}

    def _new_aux_ctx(self) -> dict[str, Any]:
        return {"kv_lens": [0], "ropes": [0], "past_key_values": self._aux_cache_factory()(self.num_expert_layers)}

    def _kv_recompute_enabled(self) -> bool:
        return str(getattr(self.policy, "kv_eviction_mode", "swap")).strip().lower() == "recompute"

    def _speculative_loopback_enabled(self) -> bool:
        """Gate Innovation 3 strictly to MorphServe `dual_path` + `use_module3_cow_loopback` (C3 fairness)."""
        if getattr(self.policy, "routing_mode", "") != "dual_path" or not bool(getattr(self.policy, "use_module3_cow_loopback", False)):
            return False
        explicit = getattr(self.policy, "enable_speculative_loopback", None)
        if explicit is not None:
            return bool(explicit)
        return os.environ.get("MORPHSERVE_SPECULATIVE_LOOPBACK", "1").strip().lower() not in ("0", "false", "no")

    def clear_all_speculative_loopback_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Drop all read-only speculative loopback caches (zero KV cost) before reclaiming live KV."""
        lock = getattr(self, "_ctx_lock", None)
        store = getattr(self, "_ctx_store", None)
        if lock is None or not store:
            return 0
        excl, freed_total = set(exclude_ctx_ids), 0
        with lock:
            for cid, sess in store.items():
                if cid not in excl and getattr(sess, "speculative_loopback", None) is not None:
                    freed_total += sess.clear_speculative_loopback()
                    self._spec_loopback_evictions = int(getattr(self, "_spec_loopback_evictions", 0)) + 1
        return freed_total

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Innovation 3: Think-time read-only speculative VAE/ViT feature prewarm (100% bit-exact, zero KV mutation)."""
        if not self._speculative_loopback_enabled():
            return {"status": "disabled"}

        def _aborted() -> bool:
            if abort_check is not None and abort_check():
                self._spec_loopback_aborts += 1
                return True
            return False

        if _aborted():
            return {"status": "aborted"}

        with self._ctx_lock:
            session = self._ctx_store.get(ctx_id)
        if session is None or session.main_ctx is None or session.is_swapped or session.is_dropped_for_recompute or session.last_img_u8 is None:
            return {"status": "not_eligible"}

        img_u8 = session.last_img_u8
        rope0 = int(session.main_ctx["ropes"][0]) if session.main_ctx.get("ropes") else 0
        existing = session.speculative_loopback
        if existing is not None and existing.matches_vae(img_u8, rope0) and existing.matches_vit(img_u8):
            return {"status": "already_warm"}

        import torch
        import torch.nn.functional as F

        if not torch.is_tensor(img_u8):
            return {"status": "not_tensor"}

        dev_type = getattr(self.device, "type", "cuda")
        is_cuda = self._is_cuda_device()
        min_headroom_mib = int(os.environ.get("MORPHSERVE_SPEC_LOOPBACK_MIN_HEADROOM_MIB", "2048"))
        if is_cuda and min_headroom_mib > 0:
            avail_b = int(self.available_kv_bytes(for_dit=True))
            if avail_b < min_headroom_mib * MIB:
                return {"status": "skipped_low_headroom", "avail_mib": round(avail_b / float(MIB), 1)}
        if _aborted():
            return {"status": "aborted"}

        ac_enabled = dev_type != "cpu"
        img_dev = img_u8.to(self.device) if img_u8.device != self.device else img_u8
        to_dev = lambda d: {k: (v.to(self.device) if (torch.is_tensor(v) and v.device != self.device) else v) for k, v in d.items()}
        try:
            with torch.inference_mode():
                vi_base, _, _ = prepare_vae_images_gpu(self.pipeline.bagel, [img_dev], [0], [0], self.pipeline.new_token_ids)
                vi_base = to_dev(vi_base)
                vae_n_tok = int(vi_base["packed_seqlens"][0].item())
                if _aborted():
                    return {"status": "aborted"}

                vae_latent = None
                vae_mod = getattr(self.pipeline, "vae", None)
                if vae_mod is not None and callable(getattr(vae_mod, "encode", None)):
                    vae_seed = 10007 + rope0
                    torch.manual_seed(vae_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(vae_seed)
                    try:
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            vae_latent = vae_mod.encode(vi_base["padded_images"])
                    except Exception:
                        vae_latent = None
                if _aborted():
                    return {"status": "aborted"}

                vti_base, _, _ = prepare_vit_images_gpu(self.pipeline.bagel, self.pipeline.image_processor, [img_dev], [0], [0], self.pipeline.new_token_ids)
                vti_base = to_dev(vti_base)
                vit_n_tok = int(vti_base["packed_seqlens"][0].item())
                if _aborted():
                    return {"status": "aborted"}

                vit_features = None
                vit_mod = getattr(self.pipeline.bagel, "vit_model", None)
                if vit_mod is not None and callable(vit_mod):
                    vit_lens = vti_base["vit_token_seqlens"]
                    cu_seqlens = F.pad(torch.cumsum(vit_lens, dim=0), (1, 0)).to(torch.int32)
                    max_seqlen = int(torch.max(vit_lens).item())
                    try:
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            vit_features = vit_mod(
                                packed_pixel_values=vti_base["packed_vit_tokens"],
                                packed_flattened_position_ids=vti_base["packed_vit_position_ids"],
                                cu_seqlens=cu_seqlens,
                                max_seqlen=max_seqlen,
                            )
                    except TypeError:
                        vit_features = None
                if _aborted():
                    return {"status": "aborted"}

            with self._ctx_lock:
                cur_sess = self._ctx_store.get(ctx_id)
                if cur_sess is not session or cur_sess.main_ctx is None or cur_sess.is_swapped or cur_sess.is_dropped_for_recompute or cur_sess.last_img_u8 is not img_u8:
                    return {"status": "stale"}
                cur_sess.speculative_loopback = SpeculativeLoopbackCache(
                    img_obj_id=id(img_u8), img_shape=tuple(int(d) for d in img_u8.shape), expected_rope0=rope0,
                    vae_base_input=vi_base, vae_latent=vae_latent, vae_num_tokens=vae_n_tok,
                    vit_base_input=vti_base, vit_features=vit_features, vit_num_tokens=vit_n_tok, created_s=time.perf_counter(),
                )
            self._spec_loopback_prewarms += 1
            return {
                "status": "ok", "has_vae_latent": vae_latent is not None,
                "has_vit_features": vit_features is not None, "cached_bytes": cur_sess.speculative_loopback.approx_bytes(),
            }
        except BaseException as exc:
            if is_oom_exception(exc):
                self._clear_exc_traceback(exc)
                return {"status": "skipped_oom"}
            raise

    def _sync_ctx_vmm_activity(self, cid: str, *, active: bool) -> None:
        with self._ctx_lock:
            session = self._ctx_store.get(cid)
        if session is None:
            return
        if active:
            session.mark_active()
        elif not self._kv_recompute_enabled():
            session.mark_thinking(trigger_watermark_check=False)

    def _pin_ctx_id(self, cid: str) -> None:
        with self._ctx_lock:
            prev = self._active_ctx_pins.get(cid, 0)
            self._active_ctx_pins[cid] = prev + 1
            try:
                self._sync_ctx_vmm_activity(cid, active=True)
            except BaseException:
                if prev <= 0:
                    self._active_ctx_pins.pop(cid, None)
                    try:
                        self._sync_ctx_vmm_activity(cid, active=False)
                    except Exception:
                        pass
                else:
                    self._active_ctx_pins[cid] = prev
                raise

    def _unpin_ctx_id(self, cid: str) -> None:
        with self._ctx_lock:
            rem = self._active_ctx_pins.get(cid, 1) - 1
            if rem <= 0:
                self._active_ctx_pins.pop(cid, None)
                self._sync_ctx_vmm_activity(cid, active=False)
            else:
                self._active_ctx_pins[cid] = rem
            if cid in self._ctx_store:
                self._ctx_last_used_s[cid] = time.perf_counter()

    @contextmanager
    def _pinned_ctx(self, *ctx_ids: str):
        for cid in ctx_ids:
            self._pin_ctx_id(cid)
        try:
            yield
        finally:
            for cid in ctx_ids:
                self._unpin_ctx_id(cid)

    def _clear_pending_for_ctx(self, ctx_id: str) -> None:
        for d in (self._pending_h2d_weight_ms, self._pending_vae_encode_ms, self._pending_loaded_layers, self._pending_h2d_weight_bytes):
            d.pop(ctx_id, None)

    def _clear_all_pending(self) -> None:
        for d in (self._pending_h2d_weight_ms, self._pending_vae_encode_ms, self._pending_loaded_layers, self._pending_h2d_weight_bytes):
            d.clear()

    def _flush_vmm_kv_swaps(self) -> None:
        if self.vmm is not None and callable(getattr(self.vmm, "flush_kv_swaps", None)):
            self.vmm.flush_kv_swaps()

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        import torch

        is_cuda = self._is_cuda_device()
        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
        if self.vmm is not None:
            extra_drv_free, cap_b = 0, None
            if self.policy.allow_vmm_overflow and is_cuda:
                free_drv, total_drv = torch.cuda.mem_get_info(self.device)
                if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
                    cap_b = int(float(raw_quota_mib) * MIB)
                elif raw_frac is not None:
                    cap_b = int(total_drv * float(raw_frac))
                if cap_b is None:
                    reserve_b = min(1536 * MIB, int(total_drv) // 16) if int(total_drv) > 0 else (1536 * MIB)
                    extra_drv_free = max(0, int(free_drv) + self._cuda_unused_reserved_bytes() - reserve_b)
            vmm_avail = compute_vmm_available_kv_bytes(
                self.vmm, has_pageable_experts=(self.pager is not None), for_dit=for_dit, extra_driver_free_bytes=extra_drv_free
            )
            vmm_st = self.vmm.stats_dict()
            vmm_includes_overflow = callable(getattr(self.vmm, "kv_free_bytes", None)) or ("kv_free_bytes" in vmm_st)
            if self.policy.allow_vmm_overflow and is_cuda:
                if cap_b is not None:
                    cur_used_b = int(torch.cuda.memory_reserved(self.device)) + int(self._vmm_physical_pool_mib() * MIB)
                    extra_b = max(0, cap_b - cur_used_b - 512 * MIB)
                    if vmm_includes_overflow:
                        in_pool = int(vmm_st.get("pool_free_bytes", 0)) + (0 if for_dit else int(vmm_st.get("expert_unpinned_bytes", 0)))
                        return min(vmm_avail, in_pool + extra_b)
                    return vmm_avail + extra_b
                if not vmm_includes_overflow:
                    return vmm_avail + extra_drv_free
            return vmm_avail

        if not is_cuda:
            return max(0, 16 * GIB - sum(s.logical_bytes() for s in self._ctx_store.values() if not s.is_swapped))
        free_drv, total_drv = torch.cuda.mem_get_info(self.device)
        if raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
            from morphserve.engine.config import bagel_quota_cuda_reserve_mib

            res_b = int(bagel_quota_cuda_reserve_mib(int(getattr(self.policy, "num_gpus", 1)), use_tripool_vmm=False) * MIB)
            return max(0, int(float(raw_quota_mib) * MIB) - int(torch.cuda.memory_allocated(self.device)) - res_b)
        if raw_frac is not None:
            return max(0, int(total_drv * float(raw_frac)) - int(torch.cuda.memory_allocated(self.device)) - 512 * MIB)
        return max(0, int(free_drv) + self._cuda_unused_reserved_bytes() - 1024 * MIB)

    def reported_kv_free_bytes(self) -> int:
        """Return true DiT-usable HBM headroom for `DualPathMorphRouter` and `MemorySlackGpuLock`."""
        import torch

        if (
            self.vmm is not None
            and self.pager is not None
            and getattr(self.policy, "gpu_memory_fraction", None) is None
            and getattr(self.policy, "gpu_memory_quota_mib", None) is None
        ):
            if not self._is_cuda_device():
                return self.available_kv_bytes(for_dit=True)
            st = self.vmm.stats_dict()
            kv_mapped = int(st.get("kv_mapped_pages_current", 0)) * int(st.get("min_granularity_bytes", 2 * MIB))
            transient_b = int(st.get("transient_mapped_handles_current", 0)) * int(st.get("super_handle_bytes", 64 * MIB))
            dit_exp = int(getattr(self.pager, "total_mirror_bytes", 0)) or (
                int(getattr(self.pager, "num_layers", 0)) * int(getattr(self.pager, "layer_stride_bytes", 0))
            )
            free_drv, _ = torch.cuda.mem_get_info(self.device)
            return max(0, (int(st.get("pool_total_bytes", 0)) - kv_mapped - transient_b - dit_exp) + int(free_drv) + self._cuda_unused_reserved_bytes() - 1024 * MIB)
        return self.available_kv_bytes()

    def _auto_idle_kv_swap_enabled(self) -> bool:
        val = getattr(self.policy, "use_idle_kv_swap", None)
        return bool(val) if val is not None else bool(self.pager is not None or getattr(self.policy, "kv_vmm_only", False))

    def _is_strict_vmm_quota_mode(self) -> bool:
        if self.vmm is None:
            return False
        return bool(
            (not bool(getattr(self.policy, "allow_vmm_overflow", True)))
            or bool(getattr(self, "_quota_constrained", False))
            or (not bool(getattr(self.vmm, "allow_overflow", True)))
        )

    def _missing_expert_handles(self, vmm_st: dict[str, Any], super_b: int) -> int:
        if self.pager is None or "expert_mapped_handles_current" not in vmm_st:
            return 0
        num_layers = int(getattr(self.pager, "num_layers", 0) or 0)
        stride_b = int(getattr(self.pager, "layer_stride_bytes", 0) or 0)
        if num_layers > 0 and stride_b > 0:
            full_h = num_layers * ((stride_b + super_b - 1) // super_b)
        else:
            dit_full = int(getattr(self.pager, "total_mirror_bytes", 0) or 0)
            full_h = (dit_full + super_b - 1) // super_b if dit_full > 0 else 0
        return max(0, full_h - int(vmm_st["expert_mapped_handles_current"])) if full_h > 0 else 0

    def _estimate_preempt_ar_vmm_demand_bytes(self, ar_msg: dict[str, Any]) -> int:
        """Conservative VMM Arena-1 byte demand for admitting an incoming AR command mid-DiT."""
        ar_cid = str(ar_msg.get("ctx_id", ""))
        with self._ctx_lock:
            ar_sess = self._ctx_store.get(ar_cid)

        restore_b = 0
        if ar_sess is not None and (ar_sess.is_swapped or ar_sess.is_dropped_for_recompute):
            exact_b: int | None = None
            pkv = ar_sess.main_pkv
            rids = getattr(pkv, "_region_ids", None) if (ar_sess.is_swapped and pkv is not None) else None
            if (
                self.vmm is not None
                and isinstance(rids, dict)
                and rids
                and callable(getattr(self.vmm, "kv_region_is_swapped", None))
                and callable(getattr(self.vmm, "kv_region_swapped_bytes", None))
            ):
                min_gran = max(1, int((self.vmm.stats_dict() if callable(getattr(self.vmm, "stats_dict", None)) else {}).get("min_granularity_bytes", 2 * MIB)))
                tot_exact = sum(
                    max(min_gran, ((max(0, int(self.vmm.kv_region_swapped_bytes(rid))) + min_gran - 1) // min_gran) * min_gran)
                    for rid in set(rids.values())
                    if self.vmm.kv_region_is_swapped(rid)
                )
                if tot_exact > 0:
                    exact_b = tot_exact
            if exact_b is not None:
                restore_b = exact_b
            else:
                raw_b = max(0, int(ar_sess.logical_bytes()))
                if raw_b > 0:
                    restore_b = 56 * MIB if raw_b <= 56 * MIB else ((raw_b + 112 * MIB - 1) // (112 * MIB)) * (112 * MIB)

        raw_imgs = ar_msg.get("image_paths")
        n_explicit = (1 if raw_imgs else 0) if isinstance(raw_imgs, str) else len(raw_imgs or ())
        n_pending = len(ar_sess.pending_vae_only_paths) if (ar_sess is not None and bool(ar_msg.get("prepare_for_dit", False))) else 0
        n_imgs = n_explicit + (1 if ar_msg.get("use_prev_image") else 0) + n_pending
        return restore_b + (max(672 * MIB, n_imgs * 336 * MIB) if n_imgs > 0 else 0) + 112 * MIB

    def _available_mid_dit_vmm_bytes(self, *, enclosing_ctx_id: str, ar_ctx_id: str) -> int:
        if self.vmm is None:
            return 0
        st = self.vmm.stats_dict()
        if "kv_dit_headroom_bytes" in st:
            free_vmm_b = max(0, int(st["kv_dit_headroom_bytes"]))
        elif "fine_pool_free_pages" in st:
            min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
            super_b = max(1, int(st.get("super_handle_bytes", int(self.policy.super_handle_mib) * MIB)))
            free_vmm_b = max(0, int(st.get("fine_pool_free_pages", 0))) * min_gran + max(0, int(st.get("super_pool_free_handles", 0)) - self._missing_expert_handles(st, super_b)) * super_b
        else:
            free_vmm_b = max(0, int(st.get("pool_free_bytes", 0)))

        reclaimable_b = 0
        auto_swap = self._auto_idle_kv_swap_enabled()
        if auto_swap or (not self._kv_recompute_enabled()):
            with self._ctx_lock:
                excluded = {enclosing_ctx_id, ar_ctx_id} | {cid for cid, cnt in self._active_ctx_pins.items() if cnt > 0}
                for cid, sess in self._ctx_store.items():
                    if cid in excluded or cid.startswith("__warm_") or not sess.has_live_main_kv():
                        continue
                    pkv = sess.main_pkv
                    if pkv is None or not (isinstance(pkv, VmmNaiveCache) or bool(getattr(pkv, "uses_vmm_backing", False))):
                        continue
                    if bool(getattr(pkv, "is_pinned_active", False)) or ((not auto_swap) and (not bool(getattr(pkv, "is_thinking", False)))):
                        continue
                    mv = getattr(pkv, "mapped_bytes", None)
                    sess_b = int(mv()) if callable(mv) else (int(mv) if isinstance(mv, (int, float)) else int(sess.logical_bytes()))
                    reclaimable_b += max(0, sess_b)
        return free_vmm_b + reclaimable_b

    def _has_mid_dit_vmm_headroom_for_ar(self, ar_msg: dict[str, Any], *, enclosing_ctx_id: str) -> bool:
        if not self._is_strict_vmm_quota_mode():
            return True
        return self._available_mid_dit_vmm_bytes(enclosing_ctx_id=enclosing_ctx_id, ar_ctx_id=str(ar_msg.get("ctx_id", ""))) >= self._estimate_preempt_ar_vmm_demand_bytes(ar_msg)

    def _release_naive_hold(self, ctx_id: str | None = None, *, force: bool = False) -> None:
        if ctx_id is not None:
            self._naive_offload_held_ctx_ids.discard(ctx_id)
        if force:
            self._naive_offload_held_ctx_ids.clear()
        if self.naive_offloader is not None and (force or not self._naive_offload_held_ctx_ids) and bool(getattr(self.naive_offloader, "_resident_on_gpu", False)):
            self._update_hwm()
            self.naive_offloader.drop_from_gpu(force=force)

    def set_release_drain_cb(self, cb: Callable[[], int] | None) -> None:
        self._release_drain_cb = cb

    def _drain_pending_releases(self) -> int:
        cb = getattr(self, "_release_drain_cb", None)
        if not callable(cb):
            return 0
        try:
            return int(cb() or 0)
        except Exception:
            return 0

    def _quota_defrag_pytorch(
        self,
        *,
        unused_thresh_bytes: int = 256 * MIB,
        cap_headroom_bytes: int = 1280 * MIB,
    ) -> bool:
        """Defragment PyTorch's caching allocator under explicit memory quota (never gated on `free_drv`)."""
        if not bool(getattr(self, "_quota_constrained", False)) or not self._is_cuda_device():
            return False
        import torch

        res_b = int(torch.cuda.memory_reserved(self.device))
        alloc_b = int(torch.cuda.memory_allocated(self.device))
        unused_b = max(0, res_b - alloc_b)
        if unused_b < 256 * MIB:
            return False
        pt_cap_mib = float((getattr(self, "_memory_plan", None) or {}).get("pytorch_cap_mib") or 0.0)
        pt_cap_b = int(pt_cap_mib * MIB) if pt_cap_mib > 0.0 else 0
        low_cap_headroom = pt_cap_b > 0 and (pt_cap_b - alloc_b) < int(cap_headroom_bytes)
        if unused_b >= int(unused_thresh_bytes) or low_cap_headroom:
            self._update_hwm()
            torch.cuda.empty_cache()
            return True
        return False

    def evict_idle_kv_to_host(
        self,
        target_free_bytes: int,
        exclude_ctx_ids: Iterable[str] = (),
        *,
        for_dit: bool = False,
        reclaim_delta_bytes: int | None = None,
    ) -> int:
        """Evict LRU unpinned think-time sessions' KV to Host Pinned DRAM until headroom or `reclaim_delta_bytes` is met."""
        freed_from_releases = 0
        if callable(getattr(self, "_release_drain_cb", None)):
            avail_before_rel = self.available_kv_bytes(for_dit=for_dit)
            if self._drain_pending_releases() > 0:
                freed_from_releases = max(0, self.available_kv_bytes(for_dit=for_dit) - avail_before_rel)
        spec_freed = 0
        if not (
            (reclaim_delta_bytes is not None and freed_from_releases >= int(reclaim_delta_bytes))
            or (reclaim_delta_bytes is None and freed_from_releases > 0 and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes))
        ):
            spec_freed = int(self.clear_all_speculative_loopback_caches(exclude_ctx_ids=exclude_ctx_ids))
        with self._ctx_lock:
            excluded = set(exclude_ctx_ids) | {cid for cid, cnt in self._active_ctx_pins.items() if cnt > 0}
            candidates = sorted(
                (
                    (self._ctx_last_used_s.get(cid, 0.0), cid, session)
                    for cid, session in self._ctx_store.items()
                    if cid not in excluded and not cid.startswith("__warm_") and session.has_live_main_kv()
                ),
                key=lambda item: item[0],
            )
            evicted_total, use_recompute = freed_from_releases + spec_freed, self._kv_recompute_enabled()
            for _, cid, session in candidates:
                if (reclaim_delta_bytes is not None and evicted_total >= int(reclaim_delta_bytes)) or (
                    reclaim_delta_bytes is None and self.available_kv_bytes(for_dit=for_dit) >= int(target_free_bytes)
                ):
                    break
                if self._active_ctx_pins.get(cid, 0) > 0 or self._ctx_store.get(cid) is not session:
                    continue
                if use_recompute:
                    reclaimed = session.drop_for_recompute(device=self.device)
                    evicted_total += reclaimed
                    if reclaimed > 0:
                        self._kv_recompute_evictions += 1
                else:
                    reclaimed, used_bundle = session.swap_out(vmm=self.vmm, use_cow=self.policy.use_module3_cow_loopback)
                    evicted_total += reclaimed
                    if used_bundle:
                        self._kv_host_swap_outs += 1
                        self._kv_host_pinned_bytes += reclaimed
        if evicted_total > 0 and self.vmm is None:
            import torch

            if torch.cuda.is_available():
                self._update_hwm()
                torch.cuda.empty_cache()
        return evicted_total

    def _reclaim_for_oom(self, exclude_ctx_ids: Iterable[str] = (), *, exc: BaseException | None = None) -> bool:
        spec_freed = self.clear_all_speculative_loopback_caches(exclude_ctx_ids=exclude_ctx_ids)
        reclaimed = self._reclaim_cuda_and_vmm_for_oom(exclude_ctx_ids, exc=exc, allow_kv_swap=self._auto_idle_kv_swap_enabled())
        return bool(spec_freed > 0 or reclaimed)

    def _try_enable_fast_ar(self, pkv: Any, reserve_tokens: int, *, exclude_ctx_ids: Iterable[str] = (), raise_on_vmm_oom: bool = False) -> None:
        if not callable(getattr(pkv, "set_fast_ar_mode", None)):
            return
        try:
            pkv.set_fast_ar_mode(True, reserve_tokens=int(reserve_tokens))
        except BaseException as exc:
            if not is_oom_exception(exc):
                raise
            self._reclaim_for_oom(exclude_ctx_ids=exclude_ctx_ids, exc=exc)
            try:
                pkv.set_fast_ar_mode(True, reserve_tokens=int(reserve_tokens))
            except BaseException as exc2:
                if not is_oom_exception(exc2):
                    raise
                pkv.set_fast_ar_mode(False)
                if raise_on_vmm_oom and isinstance(exc2, VmmOutOfMemoryError):
                    raise

    def _ensure_scoped_vae_vmm_headroom(self, vae_need_bytes: int, *, is_decode: bool, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Proactively swap only the exact `super_handle_mib`-aligned idle-KV deficit before Scoped VAE."""
        if (
            self.vmm is None
            or self.pager is None
            or self._quota_constrained
            or (not self.policy.use_scoped_vae)
            or (not self._auto_idle_kv_swap_enabled())
            or (self._should_scope_vae_fn is not None and not bool(self._should_scope_vae_fn(bool(is_decode))))
        ):
            return 0
        st = self.vmm.stats_dict()
        super_b = max(1, int(st.get("super_handle_bytes", int(self.policy.super_handle_mib) * MIB)))
        min_gran = max(1, int(st.get("min_granularity_bytes", 2 * MIB)))
        max_p_b = int(getattr(self.vmm, "max_pool_bytes", 0) or 0)
        grow_b = max(0, max_p_b - int(st.get("pool_total_bytes", 0))) if (bool(getattr(self.policy, "allow_vmm_overflow", True)) and max_p_b > 0) else 0
        missing_exp = self._missing_expert_handles(st, super_b)
        if "super_pool_free_handles" in st and "fine_pool_free_pages" in st:
            free_slots = int(st.get("super_pool_free_handles", 0)) + int(st.get("fine_pool_free_pages", 0)) // max(1, super_b // min_gran)
        else:
            free_slots = int(st.get("pool_free_bytes", 0)) // super_b
        usable_free_b = max(0, free_slots + (grow_b // super_b) - missing_exp) * super_b
        need_b = ((max(0, int(vae_need_bytes)) + super_b - 1) // super_b) * super_b
        if usable_free_b >= need_b:
            return 0
        deficit_b = need_b - usable_free_b
        reclaimed = int(self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=True) + deficit_b, exclude_ctx_ids=exclude_ctx_ids, for_dit=True, reclaim_delta_bytes=deficit_b))
        self._flush_vmm_kv_swaps()
        return reclaimed

    def _ensure_cuda_driver_headroom_for_dit(self, needed_driver_bytes: int, *, exclude_ctx_ids: Iterable[str] = ()) -> int:
        """Ensure PyTorch + CUDA driver have real headroom before DiT/VAE/NCCL spikes without thrashing warm VMM pools."""
        import torch

        if self.vmm is None or not self._is_cuda_device():
            return 0
        needed, min_raw_drv, deadband = int(needed_driver_bytes), 512 * MIB, 256 * MIB
        free_drv = int(torch.cuda.mem_get_info(self.device)[0])
        unused_pt = self._cuda_unused_reserved_bytes()
        eff_free = free_drv + unused_pt
        if eff_free >= needed and free_drv >= min_raw_drv:
            return 0

        if unused_pt >= 128 * MIB:
            self._update_hwm()
            torch.cuda.empty_cache()
            free_drv = int(torch.cuda.mem_get_info(self.device)[0])
            unused_pt = self._cuda_unused_reserved_bytes()
            eff_free = free_drv + unused_pt

        trimmed = 0
        if eff_free < needed or free_drv < min_raw_drv:
            deficit = max(max(0, needed - eff_free), max(0, min_raw_drv - free_drv))
            if deficit >= deadband or free_drv < min_raw_drv:
                trimmed += self._release_vmm_overflow_to_driver(max(deficit, deadband))
                free_drv = int(torch.cuda.mem_get_info(self.device)[0])
                eff_free = free_drv + unused_pt
            if (eff_free < needed or free_drv < min_raw_drv) and self._auto_idle_kv_swap_enabled():
                vmm_excess = max(0, int(self.vmm.stats_dict().get("pool_total_bytes", 0)) - int(round(float(self._vmm_initial_pool_mib) * MIB)))
                if vmm_excess > 0:
                    rem_def = min(max(max(0, needed - eff_free), max(0, min_raw_drv - free_drv)), vmm_excess)
                    if rem_def >= deadband or free_drv < min_raw_drv:
                        if self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=True) + rem_def, exclude_ctx_ids=exclude_ctx_ids, for_dit=True, reclaim_delta_bytes=rem_def) > 0:
                            self._flush_vmm_kv_swaps()
                            trimmed += self._release_vmm_overflow_to_driver(rem_def)
                            free_drv = int(torch.cuda.mem_get_info(self.device)[0])
        if free_drv < min_raw_drv and self._cuda_unused_reserved_bytes() >= 512 * MIB:
            self._update_hwm()
            torch.cuda.empty_cache()
        return trimmed

    def reclaim_driver_headroom(self, needed_bytes: int, exclude_ctx_ids: Iterable[str] = ()) -> int:
        import torch

        needed = max(0, int(needed_bytes))
        if needed <= 0 or not self._is_cuda_device():
            return 0
        reclaimed = 0
        if self.vmm is not None:
            reclaimed += self._ensure_cuda_driver_headroom_for_dit(needed, exclude_ctx_ids=exclude_ctx_ids)
        elif self._auto_idle_kv_swap_enabled():
            free_drv = int(torch.cuda.mem_get_info(self.device)[0])
            eff = free_drv + self._cuda_unused_reserved_bytes()
            if eff < needed:
                reclaimed += self.evict_idle_kv_to_host(max(needed, self.available_kv_bytes(for_dit=False) + (needed - eff)), exclude_ctx_ids=exclude_ctx_ids, for_dit=False)
        if int(torch.cuda.mem_get_info(self.device)[0]) < needed:
            self._update_hwm()
            torch.cuda.empty_cache()
        return reclaimed

    def _recompute_session_kv(self, ctx_id: str, session: BagelSessionContext) -> None:
        """Re-execute saved multi-turn text/image prefill history on GPU to rebuild dropped KV cache atomically."""
        import torch

        is_cuda = self._is_cuda_device()
        if is_cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.synchronize(self.device)
        t_rec0 = time.perf_counter()

        events, cfg_snap, use_cow = list(session.replay_events), session._dropped_cfg_snapshot, bool(self.policy.use_module3_cow_loopback)
        split_idx = int(cfg_snap.get("split_idx", -1)) if isinstance(cfg_snap, dict) else -1
        dit_prompt = cfg_snap.get("prompt") if isinstance(cfg_snap, dict) else None
        orig = (session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx, session.cfg_text_prefix_len, session.is_dropped_for_recompute, session._recompute_dropped_bytes, session._dropped_cfg_snapshot)

        new_main = self._new_main_ctx()
        try:
            session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx, session.cfg_text_prefix_len = new_main, None, None, 0
            if self._active_ctx_pins.get(ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(ctx_id, active=True)

            has_cfg_hist = False
            for idx, ev in enumerate(events):
                if cfg_snap is not None and 0 <= split_idx == idx:
                    has_cfg_hist = session.fork_cfg_text(self._aux_cache_factory(), use_cow=use_cow) > 0
                kind = str(ev.get("kind", ""))
                if kind == "text" and ev.get("text"):
                    self._update_text_ctx(new_main, str(ev["text"]))
                elif kind in ("image_path", "image_cpu_u8", "image_pil"):
                    img = (
                        self._load_pil(str(ev["path"]))
                        if kind == "image_path"
                        else (ev["tensor"].to(self.device) if (kind == "image_cpu_u8" and torch.is_tensor(ev.get("tensor")) and ev["tensor"].device != self.device) else ev.get("tensor" if kind == "image_cpu_u8" else "pil"))
                    )
                    if img is not None:
                        self._update_image_ctx(new_main, img, update_vae=bool(ev.get("update_vae", False)), update_vit=bool(ev.get("update_vit", True)))

            if cfg_snap is not None:
                session.rebind_cow_branches(use_cow=use_cow)
                if (not has_cfg_hist) and session.main_seq_len() > 0:
                    session.fork_cfg_img_from_main(self._aux_cache_factory(), use_cow=use_cow)
                elif dit_prompt:
                    cfg_img_ctx = self._new_aux_ctx()
                    self._update_text_ctx(cfg_img_ctx, str(dit_prompt))
                    session.cfg_img_ctx = cfg_img_ctx
            if session.last_img_u8 is not None and torch.is_tensor(session.last_img_u8) and session.last_img_u8.device != self.device:
                session.last_img_u8 = session.last_img_u8.to(self.device)
        except BaseException:
            session.drop_cfg_branches()
            _close_ctx_vmm_if_any(new_main)
            (session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx, session.cfg_text_prefix_len, session.is_dropped_for_recompute, session._recompute_dropped_bytes, session._dropped_cfg_snapshot) = orig
            raise

        session.is_dropped_for_recompute, session._recompute_dropped_bytes, session._dropped_cfg_snapshot = False, 0, None
        if is_cuda:
            torch.cuda.synchronize(self.device)
        self._kv_recompute_restores += 1
        self._kv_recompute_total_ms += (time.perf_counter() - t_rec0) * 1000.0

    def ensure_ctx_resident(self, ctx_id: str) -> int:
        with self._pinned_ctx(ctx_id):
            return self._ensure_ctx_resident(ctx_id).logical_bytes() if ctx_id in self._ctx_store else 0

    def _ensure_ctx_resident(self, ctx_id: str, extra_needed_bytes: int = 0) -> BagelSessionContext:
        session = self._ctx_store[ctx_id]
        allow_auto_swap = self._auto_idle_kv_swap_enabled()
        if session.is_dropped_for_recompute:
            req_b = session.logical_bytes() + int(extra_needed_bytes) + 256 * MIB
            if allow_auto_swap and self.available_kv_bytes() < req_b:
                self.evict_idle_kv_to_host(req_b, exclude_ctx_ids=(ctx_id,))
            try:
                self._recompute_session_kv(ctx_id, session)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc):
                    self._recompute_session_kv(ctx_id, session)
                else:
                    raise
            return session
        if session.is_swapped:
            if allow_auto_swap:
                if self.vmm is None or self._quota_constrained:
                    req_b = session.logical_bytes() + int(extra_needed_bytes) + 256 * MIB
                    if self.available_kv_bytes() < req_b:
                        self.evict_idle_kv_to_host(req_b, exclude_ctx_ids=(ctx_id,))
                elif session._swapped_host_bundle is not None:
                    need_b, avail_dit = int(session.logical_bytes()), self.available_kv_bytes(for_dit=True)
                    if need_b > 0 and avail_dit < need_b:
                        self.evict_idle_kv_to_host(need_b, exclude_ctx_ids=(ctx_id,), for_dit=True, reclaim_delta_bytes=need_b - avail_dit)
            restore_kw = dict(device=self.device, main_cache_factory=self._main_cache_factory(), aux_cache_factory=self._aux_cache_factory(), use_cow_rebind=self.policy.use_module3_cow_loopback, vmm=self.vmm)
            try:
                restored_b, from_bundle = session.ensure_resident(**restore_kw)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc):
                    restored_b, from_bundle = session.ensure_resident(**restore_kw)
                else:
                    raise
            if from_bundle:
                self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - restored_b)
                self._kv_host_swap_ins += 1
            if self._active_ctx_pins.get(ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(ctx_id, active=True)
            return session

        if allow_auto_swap and extra_needed_bytes > 0 and (self.vmm is None or self._quota_constrained):
            wm_b = int(extra_needed_bytes) + 512 * MIB
            if self.available_kv_bytes() < wm_b:
                self.evict_idle_kv_to_host(wm_b, exclude_ctx_ids=(ctx_id,))
            elif self.vmm is not None and self.pager is not None and self.available_kv_bytes(for_dit=True) < wm_b:
                self.evict_idle_kv_to_host(wm_b, exclude_ctx_ids=(ctx_id,), for_dit=True)
        return session

    def _aligned_pager_mirror_mib(self, handle_mib: int) -> int:
        if self.pager is None or int(getattr(self.pager, "total_mirror_bytes", 0)) <= 0:
            return 0
        mirror_mib = int((int(self.pager.total_mirror_bytes) + MIB - 1) // MIB)
        return ((mirror_mib + handle_mib - 1) // handle_mib) * handle_mib

    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
        import torch

        self.pacer = pacer
        is_cuda = self._is_cuda_device()
        if is_cuda:
            self._ensure_nvml_poller()
        gc.collect()
        if is_cuda:
            self._update_hwm()
            torch.cuda.empty_cache()

        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
        quota_mib = float(raw_quota_mib) if (raw_quota_mib is not None and float(raw_quota_mib) > 0.0) else None
        if is_cuda:
            free_drv, total_drv = torch.cuda.mem_get_info(self.device)
            total_dev_mib, base_pt_mib = float(total_drv) / MIB, float(torch.cuda.memory_allocated(self.device)) / MIB
        else:
            free_drv, total_drv, total_dev_mib, base_pt_mib = 0, 0, 40_960.0, 0.0
        if quota_mib is None and raw_frac is not None and float(raw_frac) < 0.999:
            quota_mib = total_dev_mib * float(raw_frac)
        self._quota_constrained = quota_mib is not None

        if self.policy.use_tripool_vmm:
            from morphserve.engine.config import bagel_quota_cuda_reserve_mib

            eff_super_mib, eff_fine_mib = int(self.policy.super_pool_mib), int(self.policy.fine_kv_pool_mib)
            eff_allow_overflow, max_pool_b = bool(self.policy.allow_vmm_overflow), 0
            eff_pt_frac: float | None = None
            eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = 0.85, 0.65, 1.0, False
            enable_40gb_arena2_vae = False
            handle_mib = max(2, int(self.policy.super_handle_mib))

            if quota_mib is not None:
                eff_allow_overflow = False
                cuda_reserve_mib = bagel_quota_cuda_reserve_mib(int(self.policy.num_gpus), use_tripool_vmm=True)
                if self.pager is not None:
                    aligned_m = self._aligned_pager_mirror_mib(handle_mib)
                    if aligned_m > 0:
                        eff_super_mib = aligned_m
                    min_pt_act = 2048.0 if int(self.policy.num_gpus) < 2 else 2560.0
                    rem_fine = max(256.0, quota_mib - base_pt_mib - min_pt_act - float(eff_super_mib) - cuda_reserve_mib)
                    eff_fine_mib = min(max(256, min(2048, eff_fine_mib)) if eff_fine_mib > 0 else 512, max(256, (int(rem_fine) // 64) * 64))
                    init_pool_mib = eff_super_mib + eff_fine_mib
                else:
                    eff_super_mib = 0
                    rem_fine = max(64.0, quota_mib - base_pt_mib - 1536.0 - cuda_reserve_mib)
                    eff_fine_mib = min(max(256, min(1024, eff_fine_mib)) if eff_fine_mib > 0 else 1024, max(64, (int(rem_fine) // 64) * 64))
                    init_pool_mib = eff_fine_mib
                pt_cap_mib = max(256.0, quota_mib - float(init_pool_mib) - cuda_reserve_mib)
                max_pool_b = int(init_pool_mib) * MIB
                if is_cuda and total_dev_mib > 0.0:
                    eff_pt_frac = min(1.0, max(0.05, pt_cap_mib / total_dev_mib))
                    torch.cuda.set_per_process_memory_fraction(eff_pt_frac, self.device)
                self._memory_plan = {
                    "quota_constrained": True, "quota_mib": round(quota_mib, 2), "super_pool_mib": int(eff_super_mib),
                    "fine_kv_pool_mib": int(eff_fine_mib), "vmm_physical_pool_mib": int(init_pool_mib),
                    "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2), "pytorch_cap_mib": round(pt_cap_mib, 2),
                    "allow_overflow": False, "prefer_kv_swap_over_expert_evict": False,
                }
            elif (self.pager is not None or bool(getattr(self.policy, "kv_vmm_only", False))) and eff_allow_overflow and is_cuda and int(total_drv) > 0:
                nccl_res = (768 + 64 * max(0, int(self.policy.num_gpus) - 8)) if (int(self.policy.num_gpus) >= 2 and str(self.policy.routing_mode) in ("dual_path", "static_nccl_fission")) else 0
                aligned_m = self._aligned_pager_mirror_mib(handle_mib)
                if aligned_m > 0:
                    eff_super_mib = min(eff_super_mib, aligned_m)
                enable_40gb_arena2_vae = (
                    os.environ.get("MORPHSERVE_40GB_ARENA2_VAE", "0").strip().lower() in ("1", "true", "yes")
                    and self.pager is not None
                    and bool(self.policy.use_scoped_vae)
                )
                if enable_40gb_arena2_vae:
                    pt_reserve_mib = max(2048, int(os.environ.get("MORPHSERVE_40GB_PT_RESERVE_MIB", "3328")))
                else:
                    pt_reserve_mib = (6912 if nccl_res > 0 else 7168) if self.pager is not None else 6656
                headroom_b = (nccl_res + pt_reserve_mib) * MIB
                avail_drv_b = int(free_drv) + self._cuda_unused_reserved_bytes()
                rem_safe = max(256, max(eff_super_mib + 256, int(max(0, avail_drv_b - headroom_b) // MIB)) - eff_super_mib)
                if self.pager is not None:
                    eff_fine_mib = min(rem_safe, min(8192, max(eff_fine_mib, max(256, (rem_safe // handle_mib) * handle_mib))))
                    init_pool_mib = eff_super_mib + eff_fine_mib
                    max_pool_b = (init_pool_mib * MIB) if rem_safe <= 8192 else max(init_pool_mib * MIB, avail_drv_b - headroom_b)
                else:
                    eff_fine_mib = min(max(eff_fine_mib, 4096), rem_safe)
                    init_pool_mib = eff_super_mib + eff_fine_mib
                    max_pool_b = max(init_pool_mib * MIB, avail_drv_b - headroom_b)
                eff_kv_high_wm, eff_kv_low_wm, eff_kv_min_idle_s, eff_prefer_kv_swap = 1.0, 0.99, 2.0, bool(self.pager is not None)
                self._memory_plan = {
                    "quota_constrained": False, "super_pool_mib": int(eff_super_mib), "fine_kv_pool_mib": int(eff_fine_mib),
                    "vmm_physical_pool_mib": int(init_pool_mib), "pt_reserve_mib": int(pt_reserve_mib), "nccl_reserve_mib": int(nccl_res),
                    "max_pool_mib": round(float(max_pool_b) / MIB, 2), "allow_overflow": True,
                    "kv_swap_high_watermark": eff_kv_high_wm, "kv_swap_low_watermark": eff_kv_low_wm,
                    "kv_swap_min_idle_s": eff_kv_min_idle_s, "prefer_kv_swap_over_expert_evict": eff_prefer_kv_swap,
                    "arena2_40gb_scoped_vae": enable_40gb_arena2_vae,
                }
            else:
                init_pool_mib = eff_super_mib + eff_fine_mib

            self._vmm_initial_pool_mib = float(init_pool_mib)
            self.vmm = TriPoolVMM(
                device=int(getattr(self, "cuda_device_index", self.rank)),
                super_pool_mib=eff_super_mib, fine_kv_pool_mib=eff_fine_mib, super_handle_mib=self.policy.super_handle_mib,
                transient_va_gib=self.policy.transient_va_gib, kv_va_gib=self.policy.kv_va_gib,
                allow_overflow=eff_allow_overflow, kv_swap_high_watermark=eff_kv_high_wm, kv_swap_low_watermark=eff_kv_low_wm,
                kv_swap_min_idle_s=eff_kv_min_idle_s, max_pool_bytes=max_pool_b, prefer_kv_swap_over_expert_evict=eff_prefer_kv_swap,
                kv_vmm_only=bool(getattr(self.policy, "kv_vmm_only", False)),
            )
            if hasattr(self.vmm, "set_scoped_torch_hooks"):
                self.vmm.set_scoped_torch_hooks(pt_quota_fraction=eff_pt_frac, pre_scope_hwm_cb=self._update_hwm)
            if self.pager is not None:
                self._initial_bound_alpha = float(self.policy.initial_alphas.get(self.rank, 1.0))
                self.pager.bind_vmm(self.vmm, initial_alpha=self._initial_bound_alpha)
                if self.policy.use_scoped_vae and hasattr(self.pager, "set_scope_vae_gate"):
                    def _should_scope_vae(is_decode: bool) -> bool:
                        if self._quota_constrained or enable_40gb_arena2_vae or not is_cuda:
                            return True
                        free_d = int(torch.cuda.mem_get_info(self.device)[0])
                        return (free_d + self._cuda_unused_reserved_bytes()) < ((5632 * MIB) if is_decode else (3072 * MIB))

                    self._should_scope_vae_fn = _should_scope_vae
                    self.pager.set_scope_vae_gate(_should_scope_vae)
        elif quota_mib is not None and is_cuda and total_dev_mib > 0.0:
            from morphserve.engine.config import bagel_quota_cuda_reserve_mib

            cuda_reserve_mib = bagel_quota_cuda_reserve_mib(int(self.policy.num_gpus), use_tripool_vmm=False)
            pt_cap_mib = max(256.0, quota_mib - cuda_reserve_mib)
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.05, pt_cap_mib / total_dev_mib)), self.device)
            self._memory_plan = {
                "quota_constrained": True, "quota_mib": round(quota_mib, 2), "super_pool_mib": 0, "fine_kv_pool_mib": 0,
                "vmm_physical_pool_mib": 0, "cuda_nccl_reserve_mib": round(cuda_reserve_mib, 2), "pytorch_cap_mib": round(pt_cap_mib, 2), "allow_overflow": False,
            }

        if self.policy.use_module3_cow_loopback:
            self.interceptor.enable_shared_prefix_cfg(min_shared_tokens=32, allow_cascade_split=bool(self.policy.allow_cascade_cfg_split))
        if bool(getattr(self.policy, "batch_invariant_decode", False)) or bool(getattr(self.policy, "strict_lossless", False)):
            self.interceptor.set_batch_invariant_decode(True)
        if self.policy.preemption_mode != "non_preemptive":
            self.sched = UnifiedPreemptiveScheduler(
                self.pipeline, mode=self.policy.preemption_mode, tpot_slo_ms=self.policy.ar_tpot_slo_ms,
                guard_ms=12.0, init_layer_ms=10.5, init_ar_step_ms=51.0, pager=self.pager,
            )

        self._update_hwm()
        return {
            "resident_alpha": self.resident_alpha(), "reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "combined_physical_mib": round(self._max_reserved_mib, 2), "vmm_physical_pool_mib": round(self._vmm_physical_pool_mib(), 2),
            "kv_free_bytes": self.reported_kv_free_bytes(),
        }

    def warmup(self) -> None:
        if self.role != "gen":
            w_ctx = self._new_aux_ctx()
            self._update_text_ctx(w_ctx, "Warmup prompt.")
            self._ctx_store["__warm_ar__"] = BagelSessionContext(w_ctx)
            tpots = self.decode_ar("__warm_ar__", max_tokens=3).get("tpots_ms") or []
            if tpots:
                self._calibrated_ar_step_ms = max(5.0, min(66.0, float(tpots[-1])))
                if self.sched is not None:
                    self.sched.ema_ar_step_ms, self.sched.guard_ms = self._calibrated_ar_step_ms, 12.0
                    self.sched.last_effective_chunk_layers = self.sched.compute_adaptive_chunk_layers()
            self.release_context("__warm_ar__")

        if self.role != "und":
            w_main, w_img = self._new_aux_ctx(), self._new_aux_ctx()
            self._update_text_ctx(w_main, "Warmup.")
            self._update_text_ctx(w_img, "Warmup.")
            self._ctx_store["__warm_dit__"] = BagelSessionContext(w_main, cfg_img_ctx=w_img)
            self.generate_dit("__warm_dit__", {"ctx_id": "__warm_dit__", "height": 512, "width": 512, "dit_steps": 2, "seed": 1, "prompt": "Warmup."})
            self.release_context("__warm_dit__")
            if self.pager is not None and self.vmm is not None:
                self.pager.set_residency_alpha(self.policy.initial_alphas.get(self.rank, 1.0))
        self.reset_peak_memory_stats()

    def _load_pil(self, rel_path: str) -> Any:
        im = self._img_cache.get(rel_path)
        if im is None:
            im = self._load_pil_from_disk(rel_path)
            if len(self._img_cache) < 512:
                self._img_cache[rel_path] = im
        return im

    def _update_text_ctx(self, ctx: dict[str, Any], prompt: str) -> None:
        import torch

        clean = prompt.removeprefix("<|im_start|>").removesuffix("<|im_end|>")
        inp, nl, nr = self.pipeline.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], prompts=[clean],
            tokenizer=self.pipeline.tokenizer, new_token_ids=self.pipeline.new_token_ids,
        )
        inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        dev_type = getattr(self.device, "type", "cuda")
        with torch.inference_mode(), torch.autocast(device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16):
            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
        ctx["kv_lens"], ctx["ropes"] = nl, nr

    def _update_image_ctx(
        self,
        ctx: dict[str, Any],
        img_or_u8: Any,
        update_vae: bool = True,
        update_vit: bool = True,
        *,
        keep_naive_resident: bool = False,
        pacer_already_held: bool = False,
        timing_out: dict[str, float] | None = None,
        speculative_cache: SpeculativeLoopbackCache | None = None,
    ) -> None:
        """Unified PIL & GPU-uint8 image injection sharing VAE seed and running ViT prep outside autocast(bf16)."""
        import numpy as np
        import torch

        swapped = failed = False
        if update_vae and self.naive_offloader is not None:
            t_sw0 = time.perf_counter()
            swapped = self.naive_offloader.swap_in_sync()
            if swapped and timing_out is not None:
                timing_out["h2d_weight_ms"] = timing_out.get("h2d_weight_ms", 0.0) + (time.perf_counter() - t_sw0) * 1000.0
                timing_out["loaded_layers"] = int(timing_out.get("loaded_layers", 0)) + int(self.num_expert_layers)
                timing_out["h2d_weight_bytes"] = int(timing_out.get("h2d_weight_bytes", 0)) + int(getattr(self.naive_offloader, "total_bytes", 0))
        try:
            orig_img_obj = img_or_u8
            is_u8 = torch.is_tensor(img_or_u8)
            if is_u8 and img_or_u8.device != self.device:
                img_or_u8 = img_or_u8.to(self.device)
            dev_type = getattr(self.device, "type", "cuda")
            is_cuda, ac_enabled = self._is_cuda_device(), dev_type != "cpu"
            to_dev = lambda d: {k: (v.to(self.device) if (torch.is_tensor(v) and v.device != self.device) else v) for k, v in d.items()}
            with torch.inference_mode():
                if update_vae:
                    t_vae0 = time.perf_counter()
                    cur_rope0 = int(ctx["ropes"][0]) if ctx.get("ropes") else 0
                    cur_kv0 = int(ctx["kv_lens"][0]) if ctx.get("kv_lens") else 0
                    vae_seed = 10007 + cur_rope0
                    torch.manual_seed(vae_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(vae_seed)
                    vae_for_call = self.pipeline.vae
                    if is_u8 and speculative_cache is not None and speculative_cache.matches_vae(orig_img_obj, cur_rope0) and speculative_cache.vae_base_input is not None:
                        vi = dict(speculative_cache.vae_base_input)
                        n_vae_tok = int(speculative_cache.vae_num_tokens)
                        vi["packed_position_ids"] = torch.full((n_vae_tok,), cur_rope0, dtype=torch.long, device=self.device)
                        nl, nr = [cur_kv0 + n_vae_tok], [cur_rope0 + 1]
                        vae_for_call = _CachedVaeEncodeProxy(self.pipeline.vae, speculative_cache.vae_latent)
                        self._spec_loopback_vae_hits += 1
                    elif is_u8:
                        vi, nl, nr = prepare_vae_images_gpu(self.pipeline.bagel, [img_or_u8], ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
                    else:
                        vi, nl, nr = self.pipeline.bagel.prepare_vae_images(
                            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[img_or_u8],
                            transforms=lambda v: (torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0).permute(2, 0, 1),
                            new_token_ids=self.pipeline.new_token_ids,
                        )
                    vi = to_dev(vi)
                    pkv_sid = int(getattr(ctx.get("past_key_values"), "session_id", 0) or 0)
                    vmm_vae0 = self.vmm.stats_dict() if (self.pager is not None and self.vmm is not None and timing_out is not None) else None
                    gen_cm = (
                        self.pager.generation_mode(prefetch_all=True, pacer=(None if pacer_already_held else self.pacer), rank=self.rank, exclude_session_ids=((pkv_sid,) if pkv_sid > 0 else ()))
                        if (self.pager is not None and self.vmm is not None)
                        else nullcontext()
                    )
                    with gen_cm:
                        if is_cuda and self.vmm is not None and self.pager is not None:
                            self._ensure_scoped_vae_vmm_headroom(2048 * MIB, is_decode=False)
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vae(vae_for_call, ctx["past_key_values"], **vi)
                    ctx["kv_lens"], ctx["ropes"] = nl, nr
                    if vmm_vae0 is not None and timing_out is not None:
                        _, d_lyrs, d_h2d_b = self._vmm_h2d_delta(vmm_vae0)
                        timing_out["loaded_layers"] = timing_out.get("loaded_layers", 0) + d_lyrs
                        timing_out["h2d_weight_bytes"] = timing_out.get("h2d_weight_bytes", 0) + d_h2d_b
                    if timing_out is not None:
                        timing_out["vae_ms"] = timing_out.get("vae_ms", 0.0) + (time.perf_counter() - t_vae0) * 1000.0

                if update_vit:
                    cur_rope_v = int(ctx["ropes"][0]) if ctx.get("ropes") else 0
                    cur_kv_v = int(ctx["kv_lens"][0]) if ctx.get("kv_lens") else 0
                    vit_cache_cm: Any = nullcontext()
                    if is_u8 and speculative_cache is not None and speculative_cache.matches_vit(orig_img_obj) and speculative_cache.vit_base_input is not None:
                        vti = dict(speculative_cache.vit_base_input)
                        n_vit_tok = int(speculative_cache.vit_num_tokens)
                        vti["packed_position_ids"] = torch.full((n_vit_tok,), cur_rope_v, dtype=torch.long, device=self.device)
                        nlv, nrv = [cur_kv_v + n_vit_tok], [cur_rope_v + 1]
                        vit_mod = getattr(self.pipeline.bagel, "vit_model", None)
                        if speculative_cache.vit_features is not None and vit_mod is not None:
                            vit_cache_cm = _one_shot_vit_cache(vit_mod, speculative_cache.vit_features)
                            self._spec_loopback_vit_hits += 1
                    elif is_u8:
                        vti, nlv, nrv = prepare_vit_images_gpu(self.pipeline.bagel, self.pipeline.image_processor, [img_or_u8], ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
                    else:
                        vti, nlv, nrv = self.pipeline.bagel.prepare_vit_images(
                            curr_kvlens=ctx["kv_lens"], curr_rope=ctx["ropes"], images=[img_or_u8],
                            transforms=lambda v: self.pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0],
                            new_token_ids=self.pipeline.new_token_ids,
                        )
                        for k in ("packed_indexes", "packed_key_value_indexes", "key_values_lens"):
                            vti.pop(k, None)
                    vti = to_dev(vti)
                    with vit_cache_cm:
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vti)
                    ctx["kv_lens"], ctx["ropes"] = nlv, nrv
        except BaseException:
            failed = True
            raise
        finally:
            if swapped and self.naive_offloader is not None and (failed or not keep_naive_resident):
                self._update_hwm()
                self.naive_offloader.drop_from_gpu()

    def _inject_image(
        self,
        session: BagelSessionContext,
        ctx: dict[str, Any],
        img: Any,
        *,
        replay_ev: dict[str, Any] | None,
        update_vae: bool,
        update_vit: bool,
        keep_naive: bool,
        pacer_already_held: bool,
        timing_out: dict[str, float] | None,
    ) -> None:
        self._update_image_ctx(
            ctx, img, update_vae=update_vae, update_vit=update_vit,
            keep_naive_resident=keep_naive, pacer_already_held=pacer_already_held, timing_out=timing_out,
            speculative_cache=session.speculative_loopback,
        )
        if replay_ev is not None and self._kv_recompute_enabled():
            session.replay_events.append({**replay_ev, "update_vae": update_vae, "update_vit": update_vit})

    def _apply_dit_turn_images_and_prompt(
        self,
        session: BagelSessionContext,
        cmd: dict[str, Any],
        *,
        can_run_vae: bool,
        prep_dit: bool,
        pacer_already_held: bool = False,
        timing_out: dict[str, float] | None = None,
    ) -> None:
        assert session.main_ctx is not None
        main_ctx, use_cow = session.main_ctx, bool(self.policy.use_module3_cow_loopback)
        keep_naive, rec_replay = bool(prep_dit and self.naive_offloader is not None), self._kv_recompute_enabled()
        kw = dict(keep_naive=keep_naive, pacer_already_held=pacer_already_held, timing_out=timing_out)

        if cmd.get("use_prev_image"):
            if cmd.get("prev_image_path"):
                p_prev = str(cmd["prev_image_path"])
                self._inject_image(session, main_ctx, self._load_pil(p_prev), replay_ev={"kind": "image_path", "path": p_prev}, update_vae=can_run_vae, update_vit=True, **kw)
                if prep_dit and not can_run_vae:
                    session.ensure_deferral().vae_paths.append(p_prev)
            elif (use_cow and session.last_img_u8 is not None) or (session.last_img_pil is None and session.last_img_u8 is not None):
                self._inject_image(session, main_ctx, session.last_img_u8, replay_ev={"kind": "image_cpu_u8", "tensor": session.last_img_u8.detach().cpu()}, update_vae=can_run_vae, update_vit=True, **kw)
                if prep_dit and not can_run_vae:
                    session.ensure_deferral().vae_u8 = True
            elif session.last_img_pil is not None:
                self._inject_image(session, main_ctx, session.last_img_pil, replay_ev={"kind": "image_pil", "pil": session.last_img_pil}, update_vae=can_run_vae, update_vit=True, **kw)
                if prep_dit and not can_run_vae:
                    session.ensure_deferral().vae_pil = True

        explicit_img_paths = list(cmd.get("image_paths") or [])
        for rel_img in explicit_img_paths:
            rel_s = str(rel_img)
            self._inject_image(session, main_ctx, self._load_pil(rel_s), replay_ev={"kind": "image_path", "path": rel_s}, update_vae=can_run_vae, update_vit=True, **kw)
            if not can_run_vae:
                if prep_dit:
                    session.ensure_deferral().vae_paths.append(rel_s)
                else:
                    session.pending_vae_only_paths.append(rel_s)

        has_prior_gen = bool(cmd.get("prev_image_path") or session.last_img_u8 is not None or session.last_img_pil is not None)
        if prep_dit and (not explicit_img_paths) and (not has_prior_gen) and session.pending_vae_only_paths:
            pending_vae_paths = list(session.pending_vae_only_paths)
            session.pending_vae_only_paths.clear()
            for vae_rel in pending_vae_paths:
                if can_run_vae:
                    self._inject_image(session, main_ctx, self._load_pil(vae_rel), replay_ev={"kind": "image_path", "path": str(vae_rel)}, update_vae=True, update_vit=False, **kw)
                else:
                    session.ensure_deferral().vae_paths.append(vae_rel)

        prompt = str(cmd["prompt"])
        if prep_dit:
            session.drop_cfg_branches()
            if rec_replay:
                session._last_dit_cfg_split_idx, session._last_dit_prompt = len(session.replay_events), prompt
            has_hist = session.fork_cfg_text(self._aux_cache_factory(), use_cow=use_cow) > 0
            self._update_text_ctx(main_ctx, prompt)
            if rec_replay:
                session.replay_events.append({"kind": "text", "text": prompt})
            session.rebind_cow_branches(use_cow=use_cow)
            if (not has_hist) and session.main_seq_len() > 0:
                session.fork_cfg_img_from_main(self._aux_cache_factory(), use_cow=use_cow)
            else:
                cfg_img_ctx = self._new_aux_ctx()
                self._update_text_ctx(cfg_img_ctx, prompt)
                session.cfg_img_ctx = cfg_img_ctx
        else:
            self._update_text_ctx(main_ctx, prompt)
            if rec_replay:
                session.replay_events.append({"kind": "text", "text": prompt})

    def _prepare_turn_inner(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        self._drain_pending_releases()
        existing = self._ctx_store.get(ctx_id)
        has_images = bool(cmd.get("use_prev_image") or cmd.get("image_paths") or (existing is not None and bool(existing.pending_vae_only_paths)))
        if self.vmm is not None and not self._quota_constrained:
            est_delta, prep_margin = ((320 * MIB) if (has_images or cmd.get("prepare_for_dit")) else (96 * MIB)), 256 * MIB
        else:
            est_delta, prep_margin = ((768 * MIB) if (has_images or cmd.get("prepare_for_dit")) else (128 * MIB)), 512 * MIB

        if existing is None:
            if self._auto_idle_kv_swap_enabled() and (self.vmm is None or self._quota_constrained) and self.available_kv_bytes() < est_delta + prep_margin:
                self.evict_idle_kv_to_host(est_delta + prep_margin, exclude_ctx_ids=(ctx_id,))
            session = BagelSessionContext(self._new_main_ctx())
            self._ctx_store[ctx_id] = session
            if self._active_ctx_pins.get(ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(ctx_id, active=True)
        else:
            session = self._ensure_ctx_resident(ctx_id, extra_needed_bytes=est_delta)

        has_images = bool(cmd.get("use_prev_image") or cmd.get("image_paths") or session.pending_vae_only_paths)
        prep_dit = bool(cmd.get("prepare_for_dit", False))
        is_ar_cmd = bool(cmd.get("max_ar_tokens")) or (cmd.get("op") in ("EXEC_AR", "EXEC_AR_PREEMPT"))
        is_fission_und = self.policy.routing_mode in ("static_nccl_fission", "twostage_shm") and self.role == "und"
        pager_partial = self.pager is not None and self.vmm is not None and self.resident_alpha() < 0.999

        if prep_dit and (not is_ar_cmd) and has_images and pager_partial and (not is_fission_und):
            img_paths = [str(x) for x in cmd.get("image_paths", [])]
            session.ensure_deferral().turn_cmd = {"use_prev_image": bool(cmd.get("use_prev_image")), "prev_image_path": cmd.get("prev_image_path"), "image_paths": img_paths, "prompt": str(cmd["prompt"])}
            n_imgs = (1 if cmd.get("use_prev_image") else 0) + len(img_paths) + len(session.pending_vae_only_paths)
            self._update_hwm()
            return session.logical_bytes() + max(1, n_imgs) * (192 * MIB)

        can_run_vae_here = prep_dit and (not is_fission_und) and (not pager_partial)
        if bool(getattr(self, "_quota_constrained", False)) and (has_images or prep_dit):
            self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
        elif has_images and can_run_vae_here and self.vmm is not None and self._is_cuda_device():
            import torch

            if int(torch.cuda.mem_get_info(self.device)[0]) < 3072 * MIB and self._cuda_unused_reserved_bytes() >= 512 * MIB:
                self._update_hwm()
                torch.cuda.empty_cache()
        timing_out: dict[str, float] = {"h2d_weight_ms": 0.0, "vae_ms": 0.0}
        try:
            with session.atomic_kv_update():
                self._apply_dit_turn_images_and_prompt(session, cmd, can_run_vae=can_run_vae_here, prep_dit=prep_dit, timing_out=timing_out)
        except BaseException:
            if prep_dit and self.naive_offloader is not None:
                self._release_naive_hold(ctx_id)
            raise

        if prep_dit:
            for key, store, cast in (
                ("h2d_weight_ms", self._pending_h2d_weight_ms, float),
                ("vae_ms", self._pending_vae_encode_ms, float),
                ("loaded_layers", self._pending_loaded_layers, int),
                ("h2d_weight_bytes", self._pending_h2d_weight_bytes, int),
            ):
                val = cast(timing_out.get(key, 0))
                if val > 0:
                    store[ctx_id] = store.get(ctx_id, cast(0)) + val
            if self.naive_offloader is not None and bool(getattr(self.naive_offloader, "_resident_on_gpu", False)):
                self._naive_offload_held_ctx_ids.add(ctx_id)

        self._update_hwm()
        return session.logical_bytes()

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        had_entry = ctx_id in self._ctx_store

        def _drop_new() -> None:
            if not had_entry:
                partial = self._ctx_store.pop(ctx_id, None)
                if partial is not None:
                    partial.close()

        with self._pinned_ctx(ctx_id):
            try:
                return self._prepare_turn_inner(ctx_id, cmd)
            except BaseException as exc:
                _drop_new()
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc):
                    try:
                        return self._prepare_turn_inner(ctx_id, cmd)
                    except BaseException:
                        _drop_new()
                        raise
                raise

    def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]:
        return self.decode_ar_batch([{"ctx_id": ctx_id, "max_ar_tokens": max_tokens, "_skip_prepare": True}])[0]

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """True `[B, D]` packed GEMM continuous batching across `B >= 1` concurrent BAGEL AR requests."""
        import torch

        if not batch_cmds:
            return []
        cids = [str(cmd["ctx_id"]) for cmd in batch_cmds]
        states: list[dict[str, Any]] = []
        end_id = self.pipeline.new_token_ids["eos_token_id"]
        dev_type = getattr(self.device, "type", "cuda")

        with self._pinned_ctx(*cids):
            for cmd in batch_cmds:
                cid, t_prep0 = str(cmd["ctx_id"]), time.perf_counter()
                enq_s = self.normalized_enqueue_time_s(cmd, default_s=t_prep0)
                if not cmd.get("_skip_prepare", False):
                    self.prepare_turn(cid, cmd)
                    if len(batch_cmds) > 1:
                        cmd["_skip_prepare"] = True
                else:
                    self._ensure_ctx_resident(cid, extra_needed_bytes=64 * MIB)
                session = self._ctx_store[cid]
                assert session.main_ctx is not None
                ctx = session.main_ctx
                start_inp = self.pipeline.bagel.prepare_start_tokens(ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids)
                states.append({
                    "ctx_id": cid, "session": session, "ctx": ctx,
                    "post_prep_len": session.main_seq_len(),
                    "curr_tokens": start_inp["packed_start_tokens"].to(self.device),
                    "curr_tok_id": int(start_inp["packed_start_tokens"].reshape(-1)[0].item()),
                    "pos_ids": start_inp["packed_query_position_ids"].to(self.device),
                    "max_tokens": max(1, int(cmd.get("max_ar_tokens", 32))),
                    "gen_ids": [], "stamps": [], "t0": enq_s, "done": False,
                })

            for st in states:
                self._try_enable_fast_ar(st["ctx"]["past_key_values"], reserve_tokens=st["max_tokens"] + 4, exclude_ctx_ids=cids)

            decode_ok = False
            try:
                with torch.inference_mode(), torch.autocast(device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16):
                    while True:
                        active = [st for st in states if not st["done"]]
                        if not active:
                            break
                        prev_lens = [st["session"].main_seq_len() for st in active]
                        try:
                            next_tokens, updated_caches = self.interceptor.forward_ar_step_batch(
                                [st["curr_tokens"] for st in active], [st["pos_ids"] for st in active], [st["ctx"]["past_key_values"] for st in active]
                            )
                        except BaseException as exc:
                            for st, plen in zip(active, prev_lens):
                                st["session"].rollback_main_kv(plen)
                            if not (is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=cids, exc=exc)):
                                raise
                            for st in active:
                                self._try_enable_fast_ar(st["ctx"]["past_key_values"], reserve_tokens=st["max_tokens"] + 4, exclude_ctx_ids=cids)
                            try:
                                next_tokens, updated_caches = self.interceptor.forward_ar_step_batch(
                                    [st["curr_tokens"] for st in active], [st["pos_ids"] for st in active], [st["ctx"]["past_key_values"] for st in active]
                                )
                            except BaseException:
                                for st, plen in zip(active, prev_lens):
                                    st["session"].rollback_main_kv(plen)
                                raise

                        next_ids, now_s = [int(x) for x in next_tokens.detach().cpu().tolist()], time.perf_counter()
                        for idx, st in enumerate(active):
                            nxt_id = next_ids[idx]
                            st["gen_ids"].append(st["curr_tok_id"])
                            st["ctx"]["past_key_values"] = updated_caches[idx]
                            st["curr_tokens"], st["curr_tok_id"], st["pos_ids"] = next_tokens[idx : idx + 1], nxt_id, st["pos_ids"] + 1
                            st["stamps"].append(now_s)
                            if len(st["gen_ids"]) >= st["max_tokens"] or (end_id is not None and nxt_id == int(end_id)):
                                st["done"] = True
                decode_ok = True
            finally:
                for st in states:
                    if not decode_ok:
                        st["session"].rollback_main_kv(st["post_prep_len"])
                    pkv_fin = st["ctx"].get("past_key_values")
                    if callable(getattr(pkv_fin, "set_fast_ar_mode", None)):
                        pkv_fin.set_fast_ar_mode(False)

            self._update_hwm()
            alpha_now, free_kv_now = self.resident_alpha(), self.reported_kv_free_bytes()
            outputs: list[dict[str, Any]] = []
            for st in states:
                ctx, session, gen_ids, stamps = st["ctx"], st["session"], st["gen_ids"], st["stamps"]
                n_tok = len(gen_ids)
                ctx["kv_lens"], ctx["ropes"] = [kl + n_tok for kl in ctx["kv_lens"]], [r + n_tok for r in ctx["ropes"]]
                session.rebind_cow_branches(use_cow=bool(self.policy.use_module3_cow_loopback))
                decoded = self.pipeline.tokenizer.decode(gen_ids) if gen_ids else ""
                clean_txt = decoded.split("<|im_end|>")[0].split("<|im_start|>")[-1]
                if self._kv_recompute_enabled() and clean_txt:
                    session.replay_events.append({"kind": "text", "text": clean_txt})
                outputs.append({
                    "text": clean_txt, "tokens": n_tok,
                    "ttft_ms": round(max(0.0, (stamps[0] - st["t0"]) * 1000.0) if stamps else 0.0, 2),
                    "tpots_ms": [round((stamps[i] - stamps[i - 1]) * 1000.0, 2) for i in range(1, len(stamps))],
                    "kv_bytes": session.logical_bytes(), "resident_alpha": alpha_now,
                    "kv_free_bytes": free_kv_now, "batched_width": len(states),
                })
            return outputs

    def _apply_pending_deferral(self, session: BagelSessionContext, *, timing_out: dict[str, float] | None = None) -> None:
        """Execute deferred `[VAE, ViT, Prompt]` or VAE-only updates atomically before `EXEC_DIT`."""
        deferral = session.pending_deferral
        if deferral is None or deferral.is_empty:
            return
        keep_naive = self.naive_offloader is not None
        with session.atomic_kv_update(preserve_existing_cfg=(deferral.turn_cmd is None)):
            session.pending_deferral = None
            if deferral.turn_cmd is not None:
                self._apply_dit_turn_images_and_prompt(session, deferral.turn_cmd, can_run_vae=True, prep_dit=True, pacer_already_held=False, timing_out=timing_out)
            assert session.main_ctx is not None
            vae_items: list[tuple[Any, dict[str, Any]]] = []
            if deferral.vae_u8 and session.last_img_u8 is not None:
                vae_items.append((session.last_img_u8, {"kind": "image_cpu_u8", "tensor": session.last_img_u8.detach().cpu()}))
            if deferral.vae_pil and session.last_img_pil is not None:
                vae_items.append((session.last_img_pil, {"kind": "image_pil", "pil": session.last_img_pil}))
            for pend_img in deferral.vae_paths:
                vae_items.append((self._load_pil(pend_img), {"kind": "image_path", "path": str(pend_img)}))
            for img, rev in vae_items:
                self._inject_image(session, session.main_ctx, img, replay_ev=rev, update_vae=True, update_vit=False, keep_naive=keep_naive, pacer_already_held=False, timing_out=timing_out)
                if session.cfg_text_ctx is not None:
                    self._update_image_ctx(session.cfg_text_ctx, img, update_vae=True, update_vit=False, keep_naive_resident=keep_naive, pacer_already_held=False, timing_out=timing_out)

    def _prepare_dit_headroom(self, ctx_id: str, height: int, width: int, *, has_pending: bool, use_idle_kv_swap: bool) -> None:
        import torch

        is_1024 = height >= 1024 or width >= 1024
        est_dit_vae = (2048 * MIB if is_1024 else 1536 * MIB) if self.policy.use_scoped_vae else (5120 * MIB if is_1024 else 3072 * MIB)
        self._drain_pending_releases()
        if self.pager is not None and self.vmm is not None:
            if self._quota_constrained:
                extra_kv = ((640 * MIB if is_1024 else 256 * MIB) if has_pending else (64 * MIB))
                if self.available_kv_bytes(for_dit=True) < extra_kv:
                    self.evict_idle_kv_to_host(extra_kv, exclude_ctx_ids=(ctx_id,), for_dit=True)
            self._ensure_cuda_driver_headroom_for_dit(est_dit_vae, exclude_ctx_ids=(ctx_id,))
        elif use_idle_kv_swap:
            est_base = int(5.5 * GIB) if is_1024 else int(3.5 * GIB)
            is_cuda = self._is_cuda_device()
            free_est = (int(torch.cuda.mem_get_info(self.device)[0]) + self._cuda_unused_reserved_bytes()) if is_cuda else self.available_kv_bytes(for_dit=False)
            if free_est < est_base:
                deficit = est_base - free_est
                if self.vmm is not None and self._release_vmm_overflow_to_driver(deficit) > 0 and is_cuda:
                    free_est = int(torch.cuda.mem_get_info(self.device)[0]) + self._cuda_unused_reserved_bytes()
                if free_est < est_base:
                    rem = est_base - free_est
                    reclaimed = self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=False) + rem, exclude_ctx_ids=(ctx_id,), for_dit=False)
                    if reclaimed > 0:
                        self._flush_vmm_kv_swaps()
                        if self.vmm is not None:
                            self._release_vmm_overflow_to_driver(rem)
                        if is_cuda:
                            self._update_hwm()
                            torch.cuda.empty_cache()

    def _make_dit_preempt_session(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        hw_key: tuple[int, int],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None,
    ) -> PreemptionSession:
        import torch

        dev_type, is_cuda = getattr(self.device, "type", "cuda"), self._is_cuda_device()
        strict_vmm_quota = self._is_strict_vmm_quota_mode()
        dit_slo_intact = bool(cmd.get("dit_slo_intact", False))
        dit_slo_slack_ms = max(0.0, float(cmd.get("dit_slo_slack_ms", 0.0)))

        def _admit_preempt_cmd(ar_msg: dict[str, Any], now_s: float) -> tuple[ArDecodeTask, tuple[str, str, BagelSessionContext]]:
            ar_cid = str(ar_msg["ctx_id"])
            with self._ctx_lock:
                ex = self._ctx_store.get(ar_cid)
                had_entry = ex is not None
                was_dropped = bool(ex.is_dropped_for_recompute) if ex is not None else False
                pre_seq, pre_kv, pre_ropes = 0, None, None
                if ex is not None:
                    if ex.main_ctx is not None:
                        pre_seq, pre_kv, pre_ropes = ex.main_seq_len(), list(ex.main_ctx["kv_lens"]), list(ex.main_ctx["ropes"])
                    elif ex._swapped_host_bundle is not None:
                        mb = (ex._swapped_host_bundle.get("branches") or {}).get("main_ctx")
                        if mb is not None and isinstance(mb[0], dict):
                            pre_kv, pre_ropes = list(mb[0].get("kv_lens") or [0]), list(mb[0].get("ropes") or [0])
                            pre_seq = next((int(ls[0][0]) for ls in (mb[0].get("layers") or ()) if ls is not None and ls[0]), 0)
                pre_rep_len = len(ex.replay_events) if ex is not None else 0
                pre_vae_only = list(ex.pending_vae_only_paths) if ex is not None else []
                pre_split, pre_prompt = (int(ex._last_dit_cfg_split_idx), ex._last_dit_prompt) if ex is not None else (-1, None)
                pre_had_cfg = bool(ex is not None and (ex.cfg_text_ctx is not None or ex.cfg_img_ctx is not None))
            pinned = prepared_ok = False
            try:
                if bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                    has_live_ar_adm = bool(
                        self.sched is not None and (self.sched.active_ar_tasks or getattr(self.sched, "_poll_has_live_ar", False))
                    )
                    self._quota_defrag_pytorch(
                        unused_thresh_bytes=(1 << 50) if has_live_ar_adm else (256 * MIB),
                        cap_headroom_bytes=1280 * MIB,
                    )
                self._pin_ctx_id(ar_cid)
                pinned = True
                self.prepare_turn(ar_cid, ar_msg)
                prepared_ok = True
                ar_session = self._ctx_store[ar_cid]
                assert ar_session.main_ctx is not None
                ar_ctx = ar_session.main_ctx
                st = self.pipeline.bagel.prepare_start_tokens(ar_ctx["kv_lens"], ar_ctx["ropes"], self.pipeline.new_token_ids)
                max_ar_toks = max(1, int(ar_msg.get("max_ar_tokens", 32)))
                pkv_ar = ar_ctx["past_key_values"]
                self._try_enable_fast_ar(pkv_ar, reserve_tokens=max_ar_toks + 4, exclude_ctx_ids=(ctx_id, ar_cid), raise_on_vmm_oom=strict_vmm_quota)
                task = ArDecodeTask(
                    req_id=str(ar_msg["cmd_id"]), kv_cache=pkv_ar,
                    curr_tokens=st["packed_start_tokens"].to(self.device), pos_ids=st["packed_query_position_ids"].to(self.device),
                    max_tokens=max_ar_toks, end_token_id=self.pipeline.new_token_ids["eos_token_id"],
                    tpot_slo_ms=float(ar_msg.get("tpot_slo_ms", self.policy.ar_tpot_slo_ms)),
                    arrival_time_s=self.normalized_enqueue_time_s(ar_msg, default_s=now_s),
                    _curr_tok_int=int(st["packed_start_tokens"].reshape(-1)[0].item()),
                )
                task.last_step_time_s = task.arrival_time_s
                return task, (str(ar_msg["cmd_id"]), ar_cid, ar_session)
            except BaseException:
                if prepared_ok:
                    if not had_entry:
                        with self._ctx_lock:
                            part = self._ctx_store.pop(ar_cid, None)
                        if part is not None:
                            part.close()
                    else:
                        cur = self._ctx_store.get(ar_cid)
                        if cur is not None:
                            if cur.main_pkv is not None and callable(getattr(cur.main_pkv, "invalidate_fast_ar", None)):
                                try:
                                    cur.main_pkv.invalidate_fast_ar()
                                except Exception:
                                    pass
                            if bool(ar_msg.get("prepare_for_dit", False)) and not pre_had_cfg:
                                cur.drop_cfg_branches()
                            del cur.replay_events[pre_rep_len:]
                            cur.pending_vae_only_paths, cur._last_dit_cfg_split_idx, cur._last_dit_prompt = pre_vae_only, pre_split, pre_prompt
                            if pre_kv is not None and pre_ropes is not None and cur.main_ctx is not None:
                                cur.rollback_main_kv(pre_seq)
                                cur.main_ctx["kv_lens"], cur.main_ctx["ropes"] = pre_kv, pre_ropes
                            elif was_dropped and cur.main_ctx is not None:
                                cur.drop_for_recompute(device=self.device)
                if pinned:
                    self._unpin_ctx_id(ar_cid)
                raise

        def _complete_preempt_task(task: ArDecodeTask, handle: tuple[str, str, BagelSessionContext]) -> None:
            c_id, ar_cid, ar_sess = handle
            self._unpin_ctx_id(ar_cid)
            assert ar_sess.main_ctx is not None
            ar_ctx = ar_sess.main_ctx
            ar_ctx["past_key_values"] = task.kv_cache
            n_tok = len(task.generated_token_ids)
            ar_ctx["kv_lens"], ar_ctx["ropes"] = [kl + n_tok for kl in ar_ctx["kv_lens"]], [r + n_tok for r in ar_ctx["ropes"]]
            ar_sess.rebind_cow_branches(use_cow=bool(self.policy.use_module3_cow_loopback))
            has_other_ar = bool(self.sched is not None and self.sched.active_ar_tasks)
            if (not has_other_ar) and bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                self._quota_defrag_pytorch(unused_thresh_bytes=384 * MIB, cap_headroom_bytes=1280 * MIB)
            if emit_preempt_ack is not None:
                decoded = self.pipeline.tokenizer.decode(task.generated_token_ids) if task.generated_token_ids else ""
                clean_txt = decoded.split("<|im_end|>")[0].split("<|im_start|>")[-1]
                if self._kv_recompute_enabled() and clean_txt:
                    ar_sess.replay_events.append({"kind": "text", "text": clean_txt})
                emit_preempt_ack({
                    "cmd_id": c_id, "rank": self.rank, "status": "ok", "ctx_id": ar_cid, "text": clean_txt, "tokens": n_tok,
                    "ttft_ms": round(task.ttft_ms(), 2), "tpots_ms": [round(x, 2) for x in task.inter_token_latencies_ms()],
                    "kv_bytes": ar_sess.logical_bytes(), "resident_alpha": self.resident_alpha(), "kv_free_bytes": self.reported_kv_free_bytes(),
                    "preempted_mid_dit": True, "batched_width": max(1, int(getattr(task, "max_batch_width", 1))),
                })

        def _abort_handle(handle: tuple[str, str, BagelSessionContext], exc: BaseException | None) -> None:
            self._unpin_ctx_id(handle[1])
            self._emit_preempt_error_ack(emit_preempt_ack, handle[0], exc, default_error="aborted mid-dit")

        def _abort_cmd(d_msg: dict[str, Any], exc: BaseException | None = None) -> None:
            self._emit_preempt_error_ack(emit_preempt_ack, str(d_msg["cmd_id"]), exc, default_error="aborted deferred mid-dit")

        def _is_heavy(ar_msg: dict[str, Any]) -> bool:
            ar_cid = str(ar_msg.get("ctx_id", ""))
            ar_sess = self._ctx_store.get(ar_cid)
            if ar_msg.get("image_paths") or ar_msg.get("prev_image_path"):
                return True
            if ar_msg.get("use_prev_image"):
                spec_c = getattr(ar_sess, "speculative_loopback", None) if ar_sess is not None else None
                if not (
                    spec_c is not None
                    and spec_c.vit_features is not None
                    and spec_c.matches_vit(getattr(ar_sess, "last_img_u8", None))
                ):
                    return True
            if ar_sess is None:
                return False
            if ar_sess.is_dropped_for_recompute:
                return True
            if not ar_sess.is_swapped:
                return False
            has_live_ar = bool(
                self.sched is not None and (self.sched.active_ar_tasks or getattr(self.sched, "_poll_has_live_ar", False))
            )
            if has_live_ar:
                return True
            if ar_sess._swapped_host_bundle is not None:
                swapped_b = int(ar_sess._swapped_host_bundle.get("total_bytes", 0))
            else:
                pkv_ar = ar_sess.main_pkv
                raw_sw = int(getattr(pkv_ar, "swapped_bytes", 0)) if pkv_ar is not None else 0
                swapped_b = raw_sw if raw_sw > 0 else int(ar_sess.logical_bytes())
            return swapped_b > 128 * MIB

        def _reclaim_for_preempt(_tasks: list[ArDecodeTask]) -> int:
            freed = self.evict_idle_kv_to_host(self.available_kv_bytes(for_dit=False) + 2048 * MIB, exclude_ctx_ids=(ctx_id,))
            if freed == 0:
                freed = self.evict_idle_kv_to_host(1 << 50, exclude_ctx_ids=(ctx_id,))
            self._flush_vmm_kv_swaps()
            return freed + self._release_vmm_overflow_to_driver(2048 * MIB)

        def _rem_dit_slack() -> float:
            if self.sched is None:
                return dit_slo_slack_ms
            rem_toks = max((max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in self.sched.active_ar_tasks), default=0)
            return dit_slo_slack_ms - float(self.sched.ar_compute_total_ms) - float(rem_toks) * float(self.sched.ema_ar_step_ms)

        def _can_admit(ar_msg: dict[str, Any]) -> bool:
            if strict_vmm_quota and not self._has_mid_dit_vmm_headroom_for_ar(ar_msg, enclosing_ctx_id=ctx_id):
                return False
            if not dit_slo_intact:
                return True
            req_toks = max(1, int(ar_msg.get("max_ar_tokens", 32)))
            prefill_ms = 140.0 if _is_heavy(ar_msg) else 45.0
            ema_ar = float(self.sched.ema_ar_step_ms) if self.sched is not None else 51.0
            if self.sched is not None and self.sched.active_ar_tasks:
                rem_act = max(max(0, int(t.max_tokens) - len(t.generated_token_ids)) for t in self.sched.active_ar_tasks)
                est_ms = prefill_ms + min(req_toks, rem_act) * 14.0 + max(0, req_toks - rem_act) * ema_ar
            else:
                est_ms = prefill_ms + req_toks * ema_ar
            return _rem_dit_slack() >= est_ms + (800.0 if bool(ar_msg.get("_slo_intact", True)) else 2000.0)

        def _should_defer_oom(ar_msg: dict[str, Any], exc: BaseException) -> bool:
            if bool(ar_msg.get("_oom_failed_outside_dit", False)) or int(ar_msg.get("_preempt_oom_defer_count", 0)) >= 2:
                return False
            if (not isinstance(exc, VmmOutOfMemoryError)) and (not strict_vmm_quota):
                return False
            ar_msg["_preempt_oom_defer_count"] = int(ar_msg.get("_preempt_oom_defer_count", 0)) + 1
            ar_cid = str(ar_msg.get("ctx_id", ""))
            if strict_vmm_quota and self._auto_idle_kv_swap_enabled() and ar_cid and ar_cid != ctx_id:
                with self._ctx_lock:
                    cur, unpinned = self._ctx_store.get(ar_cid), self._active_ctx_pins.get(ar_cid, 0) <= 0
                if cur is not None and unpinned and cur.has_live_main_kv():
                    try:
                        if self._kv_recompute_enabled():
                            cur.drop_for_recompute(device=self.device)
                        elif isinstance(cur.main_pkv, VmmNaiveCache):
                            cur.swap_out(vmm=self.vmm, use_cow=self.policy.use_module3_cow_loopback)
                    except Exception:
                        pass
            try:
                self._flush_vmm_kv_swaps()
            except Exception:
                pass
            if is_cuda:
                self._update_hwm()
                torch.cuda.empty_cache()
            return True

        def _on_dit_step_done() -> None:
            self._drain_pending_releases()
            if not (bool(getattr(self, "_quota_constrained", False)) and is_cuda):
                return
            has_live_ar = bool(self.sched is not None and self.sched.active_ar_tasks)
            self._quota_defrag_pytorch(
                unused_thresh_bytes=(1 << 50) if has_live_ar else (384 * MIB),
                cap_headroom_bytes=1280 * MIB,
            )

        return PreemptionSession(
            self.sched,
            poll_cmds=poll_preempt_cmds,
            admit_cmd=_admit_preempt_cmd if poll_preempt_cmds is not None else None,
            on_complete=_complete_preempt_task if emit_preempt_ack is not None else None,
            on_abort=_abort_handle,
            on_abort_deferred=_abort_cmd,
            on_abort_cmd=_abort_cmd,
            on_oom_reclaim=_reclaim_for_preempt if self._auto_idle_kv_swap_enabled() else None,
            on_dit_step_done=_on_dit_step_done,
            is_heavy_cmd=_is_heavy,
            can_poll_cmds=(lambda: (not dit_slo_intact) or _rem_dit_slack() >= 900.0) if (dit_slo_intact or strict_vmm_quota) else None,
            can_admit_cmd=_can_admit if (dit_slo_intact or strict_vmm_quota) else None,
            enforce_admit_gate_on_drain=strict_vmm_quota,
            should_defer_admit_oom=_should_defer_oom,
            drain_context_factory=lambda: torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16),
            init_layer_ms=self._calibrated_layer_ms_by_hw.get(hw_key, 37.0 if hw_key[0] >= 1024 else 10.5),
            preserve_layer_calibration=(hw_key in self._calibrated_layer_ms_by_hw),
            init_ar_step_ms=self._calibrated_ar_step_ms,
        )

    def _decode_dit_latents(
        self,
        session: BagelSessionContext,
        latent: Any,
        img_shape: tuple[int, int],
        *,
        want_pil: bool,
        save_tmp_path: Any,
    ) -> tuple[tuple[Any, Any] | None, float]:
        from PIL import Image
        import torch

        dev_type, is_cuda = getattr(self.device, "type", "cuda"), self._is_cuda_device()
        ev0 = torch.cuda.Event(enable_timing=True) if is_cuda else None
        ev1 = torch.cuda.Event(enable_timing=True) if is_cuda else None
        t_vd0 = time.perf_counter()
        if ev0 is not None:
            ev0.record(torch.cuda.current_stream(self.device))
        if self.policy.use_module3_cow_loopback:
            with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                img_u8 = decode_latent_to_u8_gpu(self.pipeline.bagel, self.pipeline.vae, latent, img_shape)
            if ev1 is not None:
                ev1.record(torch.cuda.current_stream(self.device))
            wall_ms = (time.perf_counter() - t_vd0) * 1000.0
            session.clear_speculative_loopback()
            if want_pil or save_tmp_path:
                pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                session.last_img_pil = pil_img
                self._save_pil_if_requested(pil_img, save_tmp_path)
            else:
                session.last_img_pil = None
            session.last_img_u8 = (
                img_u8.detach().cpu()
                if (bool(getattr(self, "_quota_constrained", False)) and is_cuda and getattr(img_u8, "is_cuda", False))
                else img_u8
            )
        else:
            with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                pil_img = self.pipeline._decode_image_from_latent(self.pipeline.bagel, self.pipeline.vae, latent, img_shape)
            if ev1 is not None:
                ev1.record(torch.cuda.current_stream(self.device))
            wall_ms = (time.perf_counter() - t_vd0) * 1000.0
            if isinstance(pil_img, (list, tuple)) and pil_img:
                pil_img = pil_img[0]
            session.clear_speculative_loopback()
            session.last_img_pil, session.last_img_u8 = pil_img, None
            self._save_pil_if_requested(pil_img, save_tmp_path)
        return ((ev0, ev1) if (ev0 is not None and ev1 is not None) else None), wall_ms

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        import torch

        try:
            from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        except ImportError:
            class OmniDiffusionSamplingParams:  # type: ignore[no-redef]
                def __init__(self, **kwargs: Any) -> None:
                    for k, v in kwargs.items():
                        setattr(self, k, v)

        dev_type, is_cuda = getattr(self.device, "type", "cuda"), self._is_cuda_device()
        height, width = int(cmd.get("height", 512)), int(cmd.get("width", 512))
        steps, seed, prompt = int(cmd.get("dit_steps", 20)), int(cmd.get("seed", 52)), str(cmd.get("prompt", ""))
        want_pil, save_tmp_path = bool(cmd.get("return_pil", False)), cmd.get("save_tmp_image_path")
        use_idle_kv_swap = bool(getattr(self.policy, "use_idle_kv_swap", False))

        with self._pinned_ctx(ctx_id):
            h2d_weight_ms = float(self._pending_h2d_weight_ms.pop(ctx_id, 0.0))
            vae_ms = float(self._pending_vae_encode_ms.pop(ctx_id, 0.0))
            loaded_layers = int(self._pending_loaded_layers.pop(ctx_id, 0))
            h2d_weight_bytes = int(self._pending_h2d_weight_bytes.pop(ctx_id, 0))
            vmm_st0 = self.vmm.stats_dict() if (self.pager is not None and self.vmm is not None) else None

            session = self._ensure_ctx_resident(ctx_id)
            has_pending = session.has_pending_deferral
            self._prepare_dit_headroom(ctx_id, height, width, has_pending=has_pending, use_idle_kv_swap=use_idle_kv_swap)

            if has_pending:
                if is_cuda:
                    if bool(getattr(self, "_quota_constrained", False)):
                        self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                    elif self.vmm is not None and int(torch.cuda.mem_get_info(self.device)[0]) < 3072 * MIB and self._cuda_unused_reserved_bytes() >= 512 * MIB:
                        self._update_hwm()
                        torch.cuda.empty_cache()
                for defer_attempt in range(3):
                    defer_timing: dict[str, float] = {"h2d_weight_ms": 0.0, "vae_ms": 0.0}
                    try:
                        self._apply_pending_deferral(session, timing_out=defer_timing)
                        h2d_weight_ms += defer_timing["h2d_weight_ms"]
                        vae_ms += defer_timing["vae_ms"]
                        loaded_layers += int(defer_timing.get("loaded_layers", 0))
                        h2d_weight_bytes += int(defer_timing.get("h2d_weight_bytes", 0))
                        break
                    except BaseException as exc:
                        if defer_attempt < 2 and is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(ctx_id,), exc=exc):
                            continue
                        self._release_naive_hold(ctx_id)
                        raise

            assert session.main_ctx is not None
            main_ctx, cfg_text_ctx, cfg_img_ctx = session.main_ctx, session.cfg_text_ctx, session.cfg_img_ctx
            sampling = OmniDiffusionSamplingParams(
                height=height, width=width, num_inference_steps=steps, seed=seed,
                extra_args={"cfg_text_scale": 4.0, "cfg_img_scale": 1.5, "cfg_interval": [0.4, 1.0], "cfg_renorm_type": "global", "cfg_renorm_min": 0.0, "timestep_shift": 3.0},
            )
            sampling.past_key_values = main_ctx["past_key_values"]
            sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [height, width]}
            if cfg_text_ctx is not None and _cache_seq_len(cfg_text_ctx.get("past_key_values"), 0) > 0:
                sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
                sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [height, width]}
            if cfg_img_ctx is not None and _cache_seq_len(cfg_img_ctx.get("past_key_values"), 0) > 0:
                sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
                sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [height, width]}

            if self.naive_offloader is not None:
                t_sw0 = time.perf_counter()
                if self.naive_offloader.swap_in_sync():
                    h2d_weight_ms += (time.perf_counter() - t_sw0) * 1000.0
                    loaded_layers += int(self.num_expert_layers)
                    h2d_weight_bytes += int(getattr(self.naive_offloader, "total_bytes", 0))

            if is_cuda:
                torch.cuda.current_stream(self.device).synchronize()
            t0, hw_key, img_shape, latents = time.perf_counter(), (height, width), (height, width), None
            excl_sids = (session.main_session_id,) if session.main_session_id > 0 else ()
            total_yield_count, preempt_yield_ms, vae_decode_ev_pair, vae_decode_wall_ms = 0, 0.0, None, 0.0

            try:
                with torch.inference_mode():
                    for dit_attempt in range(3):
                        preempt_session = self._make_dit_preempt_session(ctx_id, cmd, hw_key, poll_preempt_cmds, emit_preempt_ack)
                        prep = gp = None
                        try:
                            with preempt_session:
                                if bool(getattr(self, "_quota_constrained", False)) and is_cuda:
                                    self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                                prep = self.pipeline._forward_single({"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True)
                                gp, img_shape = prep["gen_params"], prep["image_shape"]
                                if is_cuda:
                                    if bool(getattr(self, "_quota_constrained", False)):
                                        self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                                    elif (int(img_shape[0]) >= 1024 or int(img_shape[1]) >= 1024) and int(torch.cuda.mem_get_info(self.device)[0]) < 2560 * MIB and self._cuda_unused_reserved_bytes() >= 512 * MIB:
                                        self._update_hwm()
                                        torch.cuda.empty_cache()
                                with self.interceptor.generation_session(
                                    pager=self.pager, use_cfg_patch=self.policy.use_module3_cow_loopback, scheduler=self.sched,
                                    pacer=self.pacer, rank=self.rank, prefetch_all=True, reset_cfg_stats=True, exclude_session_ids=excl_sids,
                                ):
                                    with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                                        latents, *_ = self.pipeline.bagel.generate_image(
                                            past_key_values=prep["gen_context"]["past_key_values"],
                                            cfg_text_past_key_values=prep["cfg_text_context"]["past_key_values"],
                                            cfg_img_past_key_values=prep["cfg_img_context"]["past_key_values"],
                                            num_timesteps=gp.num_timesteps, timestep_shift=gp.timestep_shift,
                                            cfg_text_scale=gp.cfg_text_scale, cfg_img_scale=gp.cfg_img_scale,
                                            cfg_interval=gp.cfg_interval, cfg_renorm_min=gp.cfg_renorm_min, cfg_renorm_type=gp.cfg_renorm_type,
                                            **prep["generation_input"],
                                            cfg_text_packed_position_ids=prep["cfg_text_packed_position_ids"],
                                            cfg_img_packed_position_ids=prep["cfg_img_packed_position_ids"],
                                            return_trajectory_latents=False, scheduler=self.pipeline.scheduler, scheduler_kwargs=self.pipeline.scheduler_kwargs,
                                        )
                                if preempt_session.calibrated_layer_ms is not None:
                                    self._calibrated_layer_ms_by_hw[hw_key] = preempt_session.calibrated_layer_ms
                                if emit_preempt_ack is not None:
                                    preempt_session.drain(stop_polling_after=True)
                                total_yield_count += preempt_session.yield_count
                                if self.sched is not None:
                                    preempt_yield_ms += float(self.sched.ar_compute_total_ms)
                            break
                        except BaseException as exc:
                            prep = gp = latents = None
                            if dit_attempt < 2 and is_oom_exception(exc) and self._reclaim_cuda_and_vmm_for_oom(
                                (ctx_id,), exc=exc, allow_kv_swap=use_idle_kv_swap,
                                kv_target_bytes=(self.available_kv_bytes(for_dit=False) + 2048 * MIB) if dit_attempt == 0 else (1 << 50),
                                kv_fallback_full=(dit_attempt == 0), overflow_trim_bytes=(2048 * MIB if dit_attempt == 0 else 0),
                            ):
                                continue
                            raise

                    session.drop_cfg_branches()
                    if self.vmm is not None and is_cuda and (int(img_shape[0]) >= 1024 or int(img_shape[1]) >= 1024):
                        if self.policy.use_scoped_vae:
                            self._ensure_scoped_vae_vmm_headroom(6144 * MIB, is_decode=True, exclude_ctx_ids=(ctx_id,))
                            if bool(getattr(self, "_quota_constrained", False)):
                                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
                            elif int(torch.cuda.mem_get_info(self.device)[0]) < 5632 * MIB and self._cuda_unused_reserved_bytes() >= 384 * MIB:
                                self._update_hwm()
                                torch.cuda.empty_cache()
                        else:
                            self._ensure_cuda_driver_headroom_for_dit(5120 * MIB, exclude_ctx_ids=(ctx_id,))

                    for vae_attempt in range(3):
                        try:
                            vae_decode_ev_pair, vae_decode_wall_ms = self._decode_dit_latents(session, latents[0], img_shape, want_pil=want_pil, save_tmp_path=save_tmp_path)
                            break
                        except BaseException as exc:
                            if vae_attempt < 2 and is_oom_exception(exc) and self._reclaim_cuda_and_vmm_for_oom((ctx_id,), exc=exc, allow_kv_swap=use_idle_kv_swap):
                                continue
                            raise
            finally:
                if is_cuda:
                    try:
                        torch.cuda.current_stream(self.device).synchronize()
                    except Exception:
                        pass
                self._update_hwm()
                self._release_naive_hold(ctx_id)

            d_h2d_ms, d_lyrs, d_h2d_b = self._vmm_h2d_delta(vmm_st0)
            h2d_weight_ms, loaded_layers, h2d_weight_bytes = h2d_weight_ms + d_h2d_ms, loaded_layers + d_lyrs, h2d_weight_bytes + d_h2d_b

            queued_restore = 0
            if (not self._quota_constrained) and self.pager is not None and self.vmm is not None and self.policy.use_scoped_vae and callable(getattr(self.pager, "restore_free_super_layers_async", None)):
                queued_restore = int(self.pager.restore_free_super_layers_async())

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if vae_decode_ev_pair is not None:
                try:
                    vae_ms += float(vae_decode_ev_pair[0].elapsed_time(vae_decode_ev_pair[1]))
                except Exception:
                    vae_ms += vae_decode_wall_ms
            else:
                vae_ms += vae_decode_wall_ms

            self._update_hwm()
            eff_alpha = self.resident_alpha()
            if queued_restore > 0 and self.pager is not None and self.pager.num_layers > 0:
                eff_alpha = min(1.0, eff_alpha + float(queued_restore) / float(self.pager.num_layers))
            return {
                "status": "ok", "ctx_id": ctx_id, "elapsed_ms": round(elapsed_ms, 2), "h2d_weight_ms": round(h2d_weight_ms, 2),
                "loaded_layers": int(loaded_layers), "h2d_weight_bytes": int(h2d_weight_bytes), "vae_ms": round(vae_ms, 2),
                "preempt_yield_ms": round(preempt_yield_ms, 2), "kv_bytes": session.logical_bytes(),
                "resident_alpha": eff_alpha, "kv_free_bytes": self.reported_kv_free_bytes(), "yield_count": total_yield_count,
            }

    def prepare_stream_send(self, ctx_id: str, include_cfg_dup: bool = False) -> tuple[dict[str, Any], list[Any]]:
        """Pin `ctx_id` in VMM and return zero-copy flat uint8 views & metadata for bounded-chunk NCCL streaming."""
        import torch

        if self._is_cuda_device():
            torch.cuda.set_device(self.device)
        with self._ctx_lock:
            session = self._ctx_store.get(ctx_id)
            if session is not None and session.is_dropped_for_recompute:
                raise _NeedsMainThreadRecomputeError(ctx_id)
            if session is not None and session.is_swapped:
                # `ADOPT-3` Direct Swapped-KV Migration (gated strictly on `!kv_vmm_only`):
                # Stream host-swapped VMM KV directly from Host Pinned DRAM -> `dst_gpu` without swap-in.
                allow_direct = bool(
                    getattr(self, "vmm", None) is not None
                    and not getattr(self.policy, "kv_vmm_only", False)
                    and session._swapped_host_bundle is None
                    and session.main_ctx is not None
                    and callable(getattr(session.main_pkv, "collect_direct_stream_views", None))
                    and callable(getattr(session.main_pkv, "pin_without_swap_in", None))
                )
                if allow_direct:
                    assert session.main_pkv is not None
                    prev_pin, prev_direct = self._active_ctx_pins.get(ctx_id, 0), self._direct_swapped_stream_pins.get(ctx_id, 0)
                    self._active_ctx_pins[ctx_id] = prev_pin + 1
                    self._direct_swapped_stream_pins[ctx_id] = prev_direct + 1
                    session.main_pkv.pin_without_swap_in(True)
                    try:
                        return collect_bagel_stream_views(session, include_cfg_text_dup=include_cfg_dup, device=self.device, allow_vmm_host_swapped=True)
                    except BaseException:
                        if prev_direct <= 0:
                            self._direct_swapped_stream_pins.pop(ctx_id, None)
                        else:
                            self._direct_swapped_stream_pins[ctx_id] = prev_direct
                        if prev_pin <= 0:
                            self._active_ctx_pins.pop(ctx_id, None)
                            session.main_pkv.pin_without_swap_in(False)
                        else:
                            self._active_ctx_pins[ctx_id] = prev_pin
                        raise
                raise _NeedsMainThreadRecomputeError(ctx_id)
            self._pin_ctx_id(ctx_id)
            try:
                return collect_bagel_stream_views(self._ensure_ctx_resident(ctx_id), include_cfg_text_dup=include_cfg_dup, device=self.device)
            except BaseException:
                self._unpin_ctx_id(ctx_id)
                raise

    def finish_stream_send(self, ctx_id: str, *, release_ctx: bool = False, stream_ptr: int | None = None) -> None:
        old: BagelSessionContext | None = None
        direct_pins = getattr(self, "_direct_swapped_stream_pins", None)
        with self._ctx_lock:
            direct_cnt = direct_pins.get(ctx_id, 0) if direct_pins is not None else 0
            if direct_cnt > 0 and direct_pins is not None:
                if direct_cnt <= 1:
                    direct_pins.pop(ctx_id, None)
                else:
                    direct_pins[ctx_id] = direct_cnt - 1
                rem = self._active_ctx_pins.get(ctx_id, 1) - 1
                if rem <= 0:
                    self._active_ctx_pins.pop(ctx_id, None)
                    if not release_ctx:
                        sess = self._ctx_store.get(ctx_id)
                        if sess is not None and sess.main_pkv is not None and callable(getattr(sess.main_pkv, "pin_without_swap_in", None)):
                            sess.main_pkv.pin_without_swap_in(False)
                else:
                    self._active_ctx_pins[ctx_id] = rem
                if ctx_id in self._ctx_store:
                    self._ctx_last_used_s[ctx_id] = time.perf_counter()
            else:
                self._unpin_ctx_id(ctx_id)
            if release_ctx:
                self._active_ctx_pins.pop(ctx_id, None)
                if direct_pins is not None:
                    direct_pins.pop(ctx_id, None)
                self._ctx_last_used_s.pop(ctx_id, None)
                self._clear_pending_for_ctx(ctx_id)
                if ctx_id in self._naive_offload_held_ctx_ids:
                    self._release_naive_hold(ctx_id)
                old = self._ctx_store.pop(ctx_id, None)
        if old is not None:
            freed_host_b = old.close(stream_ptr=stream_ptr)
            if freed_host_b > 0:
                with self._ctx_lock:
                    self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - freed_host_b)

    def _evict_for_incoming_ctx(self, new_ctx_id: str, meta: dict[str, Any]) -> None:
        est_b = int(meta.get("logical_bytes", meta.get("total_bytes", 0)))
        if not (self._auto_idle_kv_swap_enabled() and est_b > 0):
            return
        if self.vmm is not None and not self._quota_constrained:
            avail_dit = self.available_kv_bytes(for_dit=True)
            if avail_dit < est_b:
                self.evict_idle_kv_to_host(est_b, exclude_ctx_ids=(new_ctx_id,), for_dit=True, reclaim_delta_bytes=est_b - avail_dit)
        elif self.available_kv_bytes() < est_b + 512 * MIB:
            self.evict_idle_kv_to_host(est_b + 512 * MIB, exclude_ctx_ids=(new_ctx_id,))

    def prepare_stream_recv(self, new_ctx_id: str, meta: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
        self._drain_pending_releases()
        self.release_context(new_ctx_id)
        self._pin_ctx_id(new_ctx_id)
        try:
            self._evict_for_incoming_ctx(new_ctx_id, meta)
            if bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
            main_f, aux_f = self._main_cache_factory(), self._aux_cache_factory()
            try:
                return prealloc_bagel_stream_recv(meta, main_f, aux_f, self.device)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(new_ctx_id,)):
                    return prealloc_bagel_stream_recv(meta, main_f, aux_f, self.device)
                raise
        except BaseException:
            self._unpin_ctx_id(new_ctx_id)
            raise

    def commit_stream_recv(self, new_ctx_id: str, partial: dict[str, Any], meta: dict[str, Any]) -> int:
        try:
            session = finalize_bagel_stream_recv(partial, meta, aux_cache_factory=self._aux_cache_factory(), use_cow_rebind=self.policy.use_module3_cow_loopback)
            if bool(getattr(self, "_quota_constrained", False)) and session.last_img_u8 is not None and getattr(session.last_img_u8, "is_cuda", False):
                session.last_img_u8 = session.last_img_u8.detach().cpu()
            self._ctx_store[new_ctx_id] = session
            self._update_hwm()
            return session.logical_bytes()
        finally:
            self._unpin_ctx_id(new_ctx_id)

    def abort_stream_recv(self, new_ctx_id: str, partial: dict[str, Any] | None) -> None:
        if partial is not None:
            for k in ("main_ctx", "cfg_text_ctx", "cfg_img_ctx"):
                _close_ctx_vmm_if_any(partial.get(k))
        self._unpin_ctx_id(new_ctx_id)

    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> PackedTransferState:
        with self._pinned_ctx(ctx_id):
            session = self._ensure_ctx_resident(ctx_id)
            try:
                return pack_bagel_multi_context(session, include_cfg_text_dup=include_cfg_dup, device=self.device)
            except BaseException as exc:
                if is_oom_exception(exc):
                    self.reclaim_driver_headroom(max(1024 * MIB, int(session.logical_bytes()) + 512 * MIB), exclude_ctx_ids=(ctx_id,))
                    return pack_bagel_multi_context(session, include_cfg_text_dup=include_cfg_dup, device=self.device)
                raise

    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
        self._drain_pending_releases()
        self.release_context(new_ctx_id)
        with self._pinned_ctx(new_ctx_id):
            self._evict_for_incoming_ctx(new_ctx_id, meta)
            if bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=256 * MIB)
            kw = dict(main_cache_factory=self._main_cache_factory(), aux_cache_factory=self._aux_cache_factory(), use_cow_rebind=self.policy.use_module3_cow_loopback)
            try:
                session = unpack_bagel_multi_context(meta, raw_payload, **kw)
            except BaseException as exc:
                if is_oom_exception(exc) and self._reclaim_for_oom(exclude_ctx_ids=(new_ctx_id,)):
                    session = unpack_bagel_multi_context(meta, raw_payload, **kw)
                else:
                    raise
            if bool(getattr(self, "_quota_constrained", False)) and session.last_img_u8 is not None and getattr(session.last_img_u8, "is_cuda", False):
                session.last_img_u8 = session.last_img_u8.detach().cpu()
            self._ctx_store[new_ctx_id] = session
            if self._active_ctx_pins.get(new_ctx_id, 0) > 0:
                self._sync_ctx_vmm_activity(new_ctx_id, active=True)
            self._update_hwm()
            return session.logical_bytes()

    def release_context(self, ctx_id: str, *, defrag: bool = True) -> None:
        import torch

        with self._ctx_lock:
            self._active_ctx_pins.pop(ctx_id, None)
            direct_pins = getattr(self, "_direct_swapped_stream_pins", None)
            if direct_pins is not None:
                direct_pins.pop(ctx_id, None)
            self._ctx_last_used_s.pop(ctx_id, None)
            self._clear_pending_for_ctx(ctx_id)
            if ctx_id in self._naive_offload_held_ctx_ids:
                self._release_naive_hold(ctx_id)
            old = self._ctx_store.pop(ctx_id, None)
        if old is not None:
            freed_host_b = old.close()
            if freed_host_b > 0:
                with self._ctx_lock:
                    self._kv_host_pinned_bytes = max(0, self._kv_host_pinned_bytes - freed_host_b)
        if defrag and self._is_cuda_device():
            if self.vmm is None:
                self._update_hwm()
                torch.cuda.empty_cache()
            elif bool(getattr(self, "_quota_constrained", False)):
                self._quota_defrag_pytorch(unused_thresh_bytes=384 * MIB)
            elif self._cuda_unused_reserved_bytes() >= 1024 * MIB and int(torch.cuda.mem_get_info(self.device)[0]) < 4096 * MIB:
                self._update_hwm()
                torch.cuda.empty_cache()

    def reset_peak_memory_stats(self) -> None:
        self._kv_host_swap_outs = self._kv_host_swap_ins = self._kv_recompute_evictions = self._kv_recompute_restores = 0
        self._kv_recompute_total_ms = 0.0
        self._spec_loopback_prewarms = self._spec_loopback_aborts = 0
        self._spec_loopback_vae_hits = self._spec_loopback_vit_hits = self._spec_loopback_evictions = 0
        super().reset_peak_memory_stats()

    def reset_for_new_suite(self) -> float:
        self._clear_all_pending()
        self._release_naive_hold(force=True)
        for cid in [k for k in list(self._ctx_store.keys()) if not k.startswith("__warm_")]:
            self.release_context(cid)
        if not any(s.is_swapped for s in self._ctx_store.values()):
            self._kv_host_pinned_bytes = 0
        self._prepare_vmm_for_suite_reset((self.pager,))
        alpha_now = super().reset_for_new_suite()
        self._finish_suite_reset_coalesce()
        return alpha_now

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        stats = super().memory_and_vmm_stats()
        stats["swapped_kv_contexts"] = sum(1 for s in self._ctx_store.values() if s.is_swapped)
        stats["kv_host_swap_outs"] = int(stats["kv_host_swap_outs"]) + self._kv_host_swap_outs
        stats["kv_host_swap_ins"] = int(stats["kv_host_swap_ins"]) + self._kv_host_swap_ins
        stats["kv_host_pinned_bytes"] = int(stats["kv_host_pinned_bytes"]) + self._kv_host_pinned_bytes
        stats["kv_recompute_evictions"] = int(self._kv_recompute_evictions)
        stats["kv_recompute_restores"] = int(self._kv_recompute_restores)
        stats["kv_recompute_total_ms"] = round(float(self._kv_recompute_total_ms), 2)
        stats["spec_loopback_prewarms"] = int(self._spec_loopback_prewarms)
        stats["spec_loopback_aborts"] = int(self._spec_loopback_aborts)
        stats["spec_loopback_vae_hits"] = int(self._spec_loopback_vae_hits)
        stats["spec_loopback_vit_hits"] = int(self._spec_loopback_vit_hits)
        stats["spec_loopback_evictions"] = int(self._spec_loopback_evictions)
        return stats

    def close(self) -> None:
        self._stop_nvml_poller()
        self._clear_all_pending()
        self._release_naive_hold(force=True)
        for cid in list(self._ctx_store.keys()):
            self.release_context(cid)
        self.interceptor.uninstall()
        self._close_gpu_resources()
