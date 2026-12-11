"""Deep `BagelBackend` (`tight_mot`, BAGEL-7B-MoT) directly implementing `ModelBackend`.

Unifies real `vllm-omni 0.30.0` BAGEL-7B-MoT execution and lightweight unit-test pipeline execution:
- 28-layer `moe_gen` super-handle `ExpertPager` + `VmmKvCache` (`NaiveCache`-compatible Arena-1 VA).
- E1 LECP CoW 3-way CFG prefix sharing (`BagelExecutionInterceptor`, strict lossless FA2).
- E2 Zero-CPU GPU VAE -> uint8 -> ViT/VAE loopback.
- E3 Decode-only batch-invariant GEMMs (`B = 1..16`).
- Scoped-VAE Arena-2 `MemPool` + sub-step preemption hooks + `kv_eviction_mode="recompute"` replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any

from ..config import MIB, ClusterConfig
from ..kernels import (
    cow_fork_context,
    decode_latent_to_u8_gpu,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
)
from ..runtime.memory import (
    HbmBudgetManager,
    ModelMemoryProfile,
    VaeScopePolicy,
    auto_super_handle_mib,
    resolve_vmm_pool_sizes,
)
from ..runtime.preempt import PreemptionController
from ..runtime.vmm import (
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    NumaMirror,
    TriPoolVmm,
    VmmKvCache,
    build_layer_pack_plans,
)
from .bagel_interceptor import BagelExecutionInterceptor
from .vllm_quarantine import (
    load_bagel_pipeline,
    make_sampling_params,
    resolve_bagel_types,
)

BAGEL_NUM_LAYERS = 28


def _is_real_bagel_pipeline(pipeline: Any) -> bool:
    """Detect real `vllm-omni` `BagelPipeline` vs lightweight mock pipelines used in unit tests."""
    bagel = getattr(pipeline, "bagel", None)
    return bool(
        bagel is not None
        and callable(getattr(bagel, "prepare_prompts", None))
        and callable(getattr(bagel, "forward_cache_update_text", None))
        and callable(getattr(bagel, "prepare_start_tokens", None))
    )


def _resolve_bagel_super_handle_mib(pipeline: Any, configured_mib: int) -> int:
    """Honor explicit `super_handle_mib > 0`; otherwise derive from `moe_gen` per-layer raw bytes."""
    if int(configured_mib) > 0:
        return int(configured_mib)
    llm = getattr(getattr(pipeline, "bagel", None), "language_model", None)
    layers = getattr(getattr(llm, "model", llm), "layers", None) or []
    raw_sizes: list[int] = []
    for mod in layers:
        np_fn = getattr(mod, "named_parameters", None)
        if not callable(np_fn):
            continue
        tot = sum(int(p.numel()) * int(p.element_size()) for n, p in np_fn() if "moe_gen" in n)
        if tot > 0:
            raw_sizes.append(tot)
    return auto_super_handle_mib(raw_sizes)


def build_bagel_expert_partition(pipeline: Any, *, super_handle_mib: int = 0) -> ExpertPartitionSpec:
    """Identify the 28 BAGEL-7B-MoT generation-expert (`moe_gen`) parameter slabs."""
    eff_super_mib = _resolve_bagel_super_handle_mib(pipeline, super_handle_mib)
    llm = getattr(getattr(pipeline, "bagel", None), "language_model", None)
    layers = getattr(getattr(llm, "model", llm), "layers", None) or []
    plans, stride_b = build_layer_pack_plans(
        layers,
        param_filter=lambda name: "moe_gen" in name,
        super_handle_mib=eff_super_mib,
    )
    return ExpertPartitionSpec(
        name="bagel_moe_gen",
        plans=plans,
        layer_stride_bytes=stride_b,
        hook_modules=list(layers),
    )


def pack_bagel_kv_context(cache: VmmKvCache, kv_lens: list[int], ropes: list[int]) -> tuple[bytes, dict[str, Any]]:
    """Serialize a BAGEL multi-layer KV cache into a flat byte payload + tensor descriptor table."""
    import torch

    chunks: list[bytes] = []
    layers_meta: list[dict[str, Any] | None] = []
    offset = 0
    for lidx in range(cache.num_layers):
        k, v = cache.key_cache.get(lidx), cache.value_cache.get(lidx)
        if k is None or v is None:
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
        "logical_bytes": len(raw),
        "num_layers": cache.num_layers,
        "kv_lens": list(kv_lens),
        "ropes": list(ropes),
        "layers": layers_meta,
    }
    return raw, meta


def unpack_bagel_kv_context(
    raw: bytes, meta: dict[str, Any], cache: VmmKvCache, *, device: Any = "cpu"
) -> tuple[list[int], list[int]]:
    """Reconstruct a BAGEL `VmmKvCache` from packed byte payload + metadata."""
    import torch

    mv = memoryview(raw)
    for lidx, entry in enumerate(meta.get("layers") or ()):
        if entry is None:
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
        cache.append_layer(lidx, k_t, v_t)
    return list(meta.get("kv_lens") or [0]), list(meta.get("ropes") or [0])


@dataclass
class _BagelSessionState:
    cache: VmmKvCache
    kv_lens: list[int] = field(default_factory=lambda: [0])
    ropes: list[int] = field(default_factory=lambda: [0])
    last_u8_image: Any = None
    last_pil_image: Any = None
    last_image_path: str = ""
    history_prompts: list[str] = field(default_factory=list)
    replay_events: list[dict[str, Any]] = field(default_factory=list)
    has_encoded_image: bool = False
    dropped_for_recompute: bool = False


class BagelBackend:
    """Direct `ModelBackend` implementation for BAGEL-7B-MoT (`tight_mot`)."""

    def __init__(
        self,
        *,
        rank: int,
        config: ClusterConfig,
        model_dir: Path,
        bench_root: Path,
        device_index: int = 0,
        numa_node: int = 0,
        pipeline: Any | None = None,
    ) -> None:
        self.rank = int(rank)
        self.config = config
        self.model_dir = Path(model_dir)
        self.bench_root = Path(bench_root)
        self.device_index = int(device_index)
        self.numa_node = int(numa_node)

        self.pipeline = (
            pipeline if pipeline is not None else load_bagel_pipeline(self.model_dir, device_index=self.device_index)
        )
        self._is_real_pipeline = _is_real_bagel_pipeline(self.pipeline)
        self._super_handle_mib = _resolve_bagel_super_handle_mib(self.pipeline, config.vmm.super_handle_mib)
        self.partition = build_bagel_expert_partition(self.pipeline, super_handle_mib=self._super_handle_mib)
        self.pager = ExpertPager(self.partition, numa_node=self.numa_node)

        self.vmm: TriPoolVmm | None = None
        self.budget: HbmBudgetManager | None = None
        self.preempt: PreemptionController | None = None
        self._pacer: H2dLock | None = None
        self._lock = threading.RLock()
        self._sessions: dict[str, _BagelSessionState] = {}
        self._stream_direct_pins: set[str] = set()
        self._layer_hooks: list[Any] = []
        self._img_cache: dict[str, Any] = {}
        self._in_mock_dit: bool = False
        self.interceptor: BagelExecutionInterceptor | None = None

        if self._is_real_pipeline:
            self.interceptor = BagelExecutionInterceptor(
                self.pipeline,
                batch_invariant_decode=bool(config.vmm.batch_invariant_decode),
            )
            self.interceptor.install()
            if config.vmm.use_cow_cfg:
                self.interceptor.enable_shared_prefix_cfg(min_shared_tokens=32)

    def memory_profile(self) -> ModelMemoryProfile:
        return ModelMemoryProfile(
            model_family="bagel",
            cuda_nccl_reserve_mib=0.0,
            default_ar_demand_bytes=2 * self.num_dit_layers() * 2 * MIB,
            preferred_super_handle_mib=self._super_handle_mib,
            vae_scope_policy=VaeScopePolicy(force_always_scope=True),
        )

    def num_dit_layers(self) -> int:
        return self.partition.num_layers or BAGEL_NUM_LAYERS

    def sublayer_boundary_modules(self) -> list[Any]:
        """Return arithmetic-invariant post-attention boundary modules (`post_attention_layernorm`) per layer."""
        if self.interceptor is not None:
            return self.interceptor.sublayer_boundary_modules()
        mods: list[Any] = []
        for mod in self.partition.hook_modules:
            post_norm = getattr(mod, "post_attention_layernorm", None)
            if post_norm is not None and hasattr(post_norm, "register_forward_pre_hook"):
                mods.append(post_norm)
        return mods

    def total_mirror_bytes(self) -> int:
        return self.partition.total_mirror_bytes

    def gen_expert_bytes(self) -> int:
        return self.partition.total_mirror_bytes

    def resident_alpha(self) -> float:
        return self.pager.resident_alpha()

    def prepare_for_vmm_init(self, *, resolved_vmm: Any | None = None) -> None:
        """Stage `moe_gen` weights to CPU before `TriPoolVmm` pre-allocation if GPU headroom is tight."""
        if not (self._is_real_pipeline and self.config.vmm.use_vmm and self.config.vmm.use_expert_pager):
            return
        try:
            import gc
            import torch

            if not torch.cuda.is_available():
                return
            free_b, _ = torch.cuda.mem_get_info(self.device_index)
            eff_vmm = resolved_vmm or resolve_vmm_pool_sizes(
                self.config.vmm,
                total_mirror_bytes=self.total_mirror_bytes(),
                default_ar_demand_bytes=self.memory_profile().default_ar_demand_bytes,
            )
            need_b = int(eff_vmm.super_pool_mib + eff_vmm.fine_kv_pool_mib) * MIB
            if free_b >= need_b:
                return
            moved = False
            for plan in self.partition.plans:
                for ps in plan.params:
                    p = ps.param_ref
                    if p is not None and hasattr(p, "data") and getattr(p, "is_cuda", False):
                        p.data = p.data.detach().cpu()
                        moved = True
            if moved:
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def supports_stream_transfer(self) -> bool:
        return self.vmm is not None and not self.vmm.is_simulated

    def attach_expert_mirror(
        self, mirror: NumaMirror | None, *, populate: bool, pacer: H2dLock | None = None
    ) -> None:
        if self.vmm is not None and self.config.vmm.use_expert_pager:
            init_alpha = self.config.initial_alphas_map.get(self.rank, 1.0)
            self.pager.bind(
                self.vmm,
                mirror=mirror,
                populate_mirror=populate,
                initial_alpha=init_alpha,
                pacer=pacer if pacer is not None else self._pacer,
            )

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
            self.pager.bind(vmm, populate_mirror=False, initial_alpha=init_alpha, pacer=pacer)

        if self.interceptor is not None:
            self.interceptor.bind_pager(self.pager)
            preempt.set_sublayer_boundaries(bool(self.interceptor.sublayer_boundary_modules()))
        else:
            # Lightweight fake-pipeline path: attach layer & optional post_attention_layernorm hooks.
            sublayer_mods = self.sublayer_boundary_modules()
            preempt.set_sublayer_boundaries(bool(sublayer_mods))

            def _yield_hook(_m: Any, _inp: Any, _out: Any) -> None:
                if self.preempt is not None and self._in_mock_dit:
                    self.preempt.maybe_yield(boundary="post_layer")

            def _sublayer_pre_hook(_m: Any, _inp: Any) -> None:
                if self.preempt is not None and self._in_mock_dit and not self.preempt.in_ar_yield:
                    self.preempt.maybe_yield(boundary="post_attn")

            for mod in self.partition.hook_modules:
                if hasattr(mod, "register_forward_hook"):
                    self._layer_hooks.append(mod.register_forward_hook(_yield_hook))
                post_norm = getattr(mod, "post_attention_layernorm", None)
                if post_norm is not None and hasattr(post_norm, "register_forward_pre_hook"):
                    self._layer_hooks.append(post_norm.register_forward_pre_hook(_sublayer_pre_hook))

    def warmup(self) -> None:
        if not self._is_real_pipeline:
            return None
        tmp_cache = self._new_kv_cache(with_vmm=False)
        ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": tmp_cache}
        self._update_text_ctx(ctx, "Warmup.")
        tmp_cache.close()
        try:
            import torch

            dev = self._device()
            vae = getattr(self.pipeline, "vae", None)
            if vae is not None and callable(getattr(vae, "encode", None)) and getattr(dev, "type", "cpu") == "cuda":
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    dummy = torch.zeros((1, 3, 64, 64), device=dev, dtype=torch.bfloat16)
                    if self.budget is not None:
                        self.budget.scoped_vae_call(vae.encode, dummy, is_decode=False, height=64, width=64)
                    else:
                        vae.encode(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
        except Exception:
            pass

    def _device(self) -> Any:
        import torch

        dev = getattr(self.pipeline, "device", None)
        if dev is not None:
            return torch.device(dev)
        return torch.device(f"cuda:{self.device_index}") if torch.cuda.is_available() else torch.device("cpu")

    def _new_kv_cache(self, *, with_vmm: bool = True) -> VmmKvCache:
        base_cls = resolve_bagel_types().naive_cache_cls
        return VmmKvCache.create_compat(base_cls, self.num_dit_layers(), vmm=(self.vmm if with_vmm else None))

    def _new_aux_cache(self, num_layers: int) -> Any:
        base_cls = resolve_bagel_types().naive_cache_cls
        return VmmKvCache.create_compat(base_cls, num_layers, vmm=None)

    def _evict_session_on_pressure(self, sess: _BagelSessionState) -> int:
        """Demand-driven Arena-1 eviction: zero-knob cost-aware drop vs. host swap."""
        mode = self.config.vmm.kv_eviction_mode
        if mode == "recompute" or (mode == "cost_aware" and not sess.has_encoded_image):
            freed = int(sess.cache.logical_bytes())
            sess.cache.truncate(0)
            sess.kv_lens, sess.ropes = [0], [0]
            sess.dropped_for_recompute = True
            return freed
        return int(sess.cache.swap_out())

    def _get_session(self, ctx_id: str) -> _BagelSessionState:
        with self._lock:
            sess = self._sessions.get(ctx_id)
            if sess is None:
                cache = self._new_kv_cache(with_vmm=True)
                sess = _BagelSessionState(cache=cache)
                self._sessions[ctx_id] = sess
                if self.budget is not None:
                    self.budget.register_cache(
                        ctx_id, cache, evict_cb=lambda _s=sess: self._evict_session_on_pressure(_s)
                    )
            return sess

    def _load_pil(self, path_str: str) -> Any:
        cached = self._img_cache.get(path_str)
        if cached is not None:
            return cached
        from PIL import Image

        p = Path(path_str) if os.path.isabs(path_str) else (self.bench_root / path_str)
        with Image.open(p) as raw:
            im = raw.convert("RGB")
            im.load()
        if len(self._img_cache) < 256:
            self._img_cache[path_str] = im
        return im

    def _update_text_ctx(self, ctx: dict[str, Any], prompt: str) -> None:
        import torch

        clean = str(prompt).removeprefix("<|im_start|>").removesuffix("<|im_end|>")
        dev = self._device()
        dev_type = getattr(dev, "type", "cpu")
        inp, nl, nr = self.pipeline.bagel.prepare_prompts(
            curr_kvlens=ctx["kv_lens"],
            curr_rope=ctx["ropes"],
            prompts=[clean],
            tokenizer=self.pipeline.tokenizer,
            new_token_ids=self.pipeline.new_token_ids,
        )
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.inference_mode(), torch.autocast(
            device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16
        ):
            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_text(ctx["past_key_values"], **inp)
        ctx["kv_lens"], ctx["ropes"] = nl, nr

    def _update_image_ctx(
        self,
        ctx: dict[str, Any],
        img_or_u8: Any,
        *,
        update_vae: bool = True,
        update_vit: bool = True,
    ) -> None:
        """Unified PIL & GPU-uint8 image injection into `ctx` (runs E2 GPU loopback when uint8 tensor)."""
        import numpy as np
        import torch

        dev = self._device()
        dev_type = getattr(dev, "type", "cpu")
        ac_enabled = dev_type != "cpu"
        is_u8 = torch.is_tensor(img_or_u8)
        if is_u8 and img_or_u8.device != dev:
            img_or_u8 = img_or_u8.to(dev)

        def _to_dev(d: dict[str, Any]) -> dict[str, Any]:
            return {k: (v.to(dev) if (torch.is_tensor(v) and v.device != dev) else v) for k, v in d.items()}

        with torch.inference_mode():
            if update_vae and getattr(self.pipeline, "vae", None) is not None:
                if is_u8:
                    vi, nl, nr = prepare_vae_images_gpu(
                        self.pipeline.bagel, [img_or_u8], ctx["kv_lens"], ctx["ropes"], self.pipeline.new_token_ids
                    )
                else:
                    vi, nl, nr = self.pipeline.bagel.prepare_vae_images(
                        curr_kvlens=ctx["kv_lens"],
                        curr_rope=ctx["ropes"],
                        images=[img_or_u8],
                        transforms=lambda v: (
                            torch.from_numpy(np.array(v.convert("RGB"), copy=True)).float() / 127.5 - 1.0
                        ).permute(2, 0, 1),
                        new_token_ids=self.pipeline.new_token_ids,
                    )
                vi = _to_dev(vi)
                if self.budget is not None:
                    img_h, img_w = (int(img_or_u8.shape[-2]), int(img_or_u8.shape[-1])) if (is_u8 and img_or_u8.ndim >= 2) else (
                        int(getattr(img_or_u8, "height", 512)),
                        int(getattr(img_or_u8, "width", 512)),
                    )
                    gen_cm: Any = None
                    budget_ref = self.budget
                    pager_ref = self.pager
                    raw_vae = self.pipeline.vae

                    class _ScopedVaeEncodeProxy:
                        def encode(self, *args: Any, **kwargs: Any) -> Any:
                            nonlocal gen_cm
                            out = budget_ref.scoped_vae_call(
                                raw_vae.encode, *args, is_decode=False, height=img_h, width=img_w, **kwargs
                            )
                            # Re-pin/load any evicted moe_gen layers before BAGEL transformer forward runs.
                            if gen_cm is None:
                                gen_cm = pager_ref.generation_mode(async_prefetch=False)
                                gen_cm.__enter__()
                            return out

                        def __getattr__(self, name: str) -> Any:
                            return getattr(raw_vae, name)

                    try:
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vae(
                                _ScopedVaeEncodeProxy(), ctx["past_key_values"], **vi
                            )
                    finally:
                        if gen_cm is not None:
                            gen_cm.__exit__(None, None, None)
                else:
                    with self.pager.generation_mode():
                        with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                            ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vae(
                                self.pipeline.vae, ctx["past_key_values"], **vi
                            )
                ctx["kv_lens"], ctx["ropes"] = nl, nr

            if update_vit:
                if is_u8:
                    vti, nlv, nrv = prepare_vit_images_gpu(
                        self.pipeline.bagel,
                        [img_or_u8],
                        ctx["kv_lens"],
                        ctx["ropes"],
                        self.pipeline.new_token_ids,
                        image_processor=getattr(self.pipeline, "image_processor", None),
                    )
                else:
                    vti, nlv, nrv = self.pipeline.bagel.prepare_vit_images(
                        curr_kvlens=ctx["kv_lens"],
                        curr_rope=ctx["ropes"],
                        images=[img_or_u8],
                        transforms=lambda v: self.pipeline.image_processor(images=v, return_tensors="pt").pixel_values[0],
                        new_token_ids=self.pipeline.new_token_ids,
                    )
                    for k in ("packed_indexes", "packed_key_value_indexes", "key_values_lens"):
                        vti.pop(k, None)
                vti = _to_dev(vti)
                with torch.autocast(device_type=dev_type, enabled=ac_enabled, dtype=torch.bfloat16):
                    ctx["past_key_values"] = self.pipeline.bagel.forward_cache_update_vit(ctx["past_key_values"], **vti)
                ctx["kv_lens"], ctx["ropes"] = nlv, nrv

    def _ensure_session_resident_or_recompute(self, sess: _BagelSessionState) -> None:
        if sess.dropped_for_recompute:
            sess.dropped_for_recompute = False
            sess.kv_lens, sess.ropes = [0], [0]
            if self._is_real_pipeline:
                ctx = {"kv_lens": sess.kv_lens, "ropes": sess.ropes, "past_key_values": sess.cache}
                for ev in list(sess.replay_events):
                    kind = ev.get("kind")
                    if kind == "text":
                        self._update_text_ctx(ctx, str(ev["text"]))
                    elif kind == "image_u8" and ev.get("tensor") is not None:
                        self._update_image_ctx(
                            ctx,
                            ev["tensor"],
                            update_vae=bool(ev.get("update_vae", False)),
                            update_vit=bool(ev.get("update_vit", True)),
                        )
                    elif kind == "image_path":
                        self._update_image_ctx(
                            ctx,
                            self._load_pil(str(ev["path"])),
                            update_vae=bool(ev.get("update_vae", False)),
                            update_vit=bool(ev.get("update_vit", True)),
                        )
                    elif kind == "image_pil" and ev.get("pil") is not None:
                        self._update_image_ctx(
                            ctx,
                            ev["pil"],
                            update_vae=bool(ev.get("update_vae", False)),
                            update_vit=bool(ev.get("update_vit", True)),
                        )
                sess.kv_lens, sess.ropes = ctx["kv_lens"], ctx["ropes"]
        else:
            sess.cache.ensure_resident()

    def _inject_turn_images(
        self,
        sess: _BagelSessionState,
        ctx: dict[str, Any],
        *,
        image_paths: tuple[str, ...],
        use_prev_image: bool,
        update_vae: bool,
        update_vit: bool,
    ) -> None:
        rec = self.config.vmm.kv_eviction_mode in ("cost_aware", "recompute")
        if use_prev_image:
            if self.config.vmm.use_gpu_loopback and sess.last_u8_image is not None:
                sess.has_encoded_image = True
                self._update_image_ctx(ctx, sess.last_u8_image, update_vae=update_vae, update_vit=update_vit)
                if rec:
                    sess.replay_events.append({
                        "kind": "image_u8",
                        "tensor": sess.last_u8_image.detach().cpu(),
                        "update_vae": update_vae,
                        "update_vit": update_vit,
                    })
            elif sess.last_pil_image is not None:
                sess.has_encoded_image = True
                self._update_image_ctx(ctx, sess.last_pil_image, update_vae=update_vae, update_vit=update_vit)
                if rec:
                    sess.replay_events.append({
                        "kind": "image_pil",
                        "pil": sess.last_pil_image,
                        "update_vae": update_vae,
                        "update_vit": update_vit,
                    })
            elif sess.last_image_path:
                sess.has_encoded_image = True
                self._update_image_ctx(
                    ctx, self._load_pil(sess.last_image_path), update_vae=update_vae, update_vit=update_vit
                )
                if rec:
                    sess.replay_events.append({
                        "kind": "image_path",
                        "path": sess.last_image_path,
                        "update_vae": update_vae,
                        "update_vit": update_vit,
                    })
        for p in image_paths:
            sess.has_encoded_image = True
            self._update_image_ctx(ctx, self._load_pil(str(p)), update_vae=update_vae, update_vit=update_vit)
            if rec:
                sess.replay_events.append({
                    "kind": "image_path",
                    "path": str(p),
                    "update_vae": update_vae,
                    "update_vit": update_vit,
                })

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
        self._ensure_session_resident_or_recompute(sess)
        prev_len = sess.cache.seq_len()
        prev_kv_lens, prev_ropes = list(sess.kv_lens), list(sess.ropes)
        prev_replay_len = len(sess.replay_events)

        if not self._is_real_pipeline:
            if use_prev_image and sess.last_u8_image is not None and self.config.vmm.use_gpu_loopback:
                bagel = getattr(self.pipeline, "bagel", None)
                tok_ids = getattr(self.pipeline, "new_token_ids", None)
                if bagel is not None and tok_ids is not None:
                    prepare_vit_images_gpu(bagel, [sess.last_u8_image], sess.kv_lens, sess.ropes, tok_ids)
                    prepare_vae_images_gpu(bagel, [sess.last_u8_image], sess.kv_lens, sess.ropes, tok_ids)
            tokens_emitted = [0]
            gen_fn = getattr(self.pipeline, "generate_text", None)

            def _mock_step() -> tuple[int, bool]:
                tokens_emitted[0] += 1
                return 100 + tokens_emitted[0], tokens_emitted[0] >= max(1, int(max_tokens))

            def _mock_rollback() -> None:
                sess.cache.truncate(prev_len)
                sess.kv_lens, sess.ropes = prev_kv_lens, prev_ropes

            def _mock_finalize(tok_ids_out: list[int]) -> dict[str, Any]:
                text = (
                    str(gen_fn(prompt, max_new_tokens=max_tokens))
                    if callable(gen_fn)
                    else f"bagel_r{self.rank}_toks{len(tok_ids_out)}"
                )
                sess.history_prompts.append(prompt)
                return {"text": text, "kv_bytes": max(4096, sess.cache.logical_bytes()), "bridge_bytes": 0}

            return {"step_fn": _mock_step, "rollback_fn": _mock_rollback, "finalize_fn": _mock_finalize}

        import torch

        dev = self._device()
        ctx = {"kv_lens": list(sess.kv_lens), "ropes": list(sess.ropes), "past_key_values": sess.cache}
        self._inject_turn_images(
            sess,
            ctx,
            image_paths=image_paths,
            use_prev_image=use_prev_image,
            update_vae=bool(prepare_for_dit and self.resident_alpha() >= 0.999),
            update_vit=True,
        )
        self._update_text_ctx(ctx, prompt)
        if self.config.vmm.kv_eviction_mode in ("cost_aware", "recompute"):
            sess.replay_events.append({"kind": "text", "text": prompt})
        sess.kv_lens, sess.ropes = ctx["kv_lens"], ctx["ropes"]

        start_inp = self.pipeline.bagel.prepare_start_tokens(
            sess.kv_lens, sess.ropes, self.pipeline.new_token_ids
        )
        end_id = self.pipeline.new_token_ids.get("eos_token_id")
        emitted_ids: list[int] = []
        assert self.interceptor is not None

        handle: dict[str, Any] = {
            "sess": sess,
            "curr_token": start_inp["packed_start_tokens"].to(dev),
            "curr_tok_id": int(start_inp["packed_start_tokens"].reshape(-1)[0].item()),
            "pos_ids": start_inp["packed_query_position_ids"].to(dev),
            "end_id": end_id,
            "max_tokens": max(1, int(max_tokens)),
            "emitted_ids": emitted_ids,
        }

        def _real_step() -> tuple[int, bool]:
            return self._step_ar_microbatch([handle])[0]

        def _real_rollback() -> None:
            sess.cache.truncate(prev_len)
            sess.kv_lens, sess.ropes = prev_kv_lens, prev_ropes
            del sess.replay_events[prev_replay_len:]

        def _real_finalize(tok_ids_out: list[int]) -> dict[str, Any]:
            n_tok = len(emitted_ids) if emitted_ids else len(tok_ids_out)
            sess.kv_lens = [kl + n_tok for kl in sess.kv_lens]
            sess.ropes = [r + n_tok for r in sess.ropes]
            decoded_src = emitted_ids if emitted_ids else tok_ids_out
            raw_txt = self.pipeline.tokenizer.decode(decoded_src) if decoded_src else ""
            clean_txt = raw_txt.split("<|im_end|>")[0].split("<|im_start|>")[-1].strip()
            sess.history_prompts.append(prompt)
            if self.config.vmm.kv_eviction_mode in ("cost_aware", "recompute") and clean_txt:
                sess.replay_events.append({"kind": "text", "text": clean_txt})
            return {"text": clean_txt, "kv_bytes": max(4096, sess.cache.logical_bytes()), "bridge_bytes": 0}

        return {
            "step_fn": _real_step,
            "rollback_fn": _real_rollback,
            "finalize_fn": _real_finalize,
            "batch_key": self.interceptor,
            "batch_handle": handle,
            "batch_step_fn": self._step_ar_microbatch,
        }

    def _step_ar_microbatch(self, handles: list[dict[str, Any]]) -> list[tuple[int, bool]]:
        """Execute one coalesced `[B, D]` AR decode step across `B >= 1` BAGEL sessions."""
        import torch

        assert self.interceptor is not None
        dev_type = getattr(self._device(), "type", "cpu")
        toks = [h["curr_token"] for h in handles]
        pos = [h["pos_ids"] for h in handles]
        caches = [h["sess"].cache for h in handles]
        with torch.inference_mode(), torch.autocast(
            device_type=dev_type, enabled=(dev_type != "cpu"), dtype=torch.bfloat16
        ):
            next_toks, updated = self.interceptor.forward_ar_step_batch(toks, pos, caches)
        flat_next = next_toks.reshape(-1)
        out: list[tuple[int, bool]] = []
        for idx, h in enumerate(handles):
            h["sess"].cache = updated[idx]
            nxt_id = int(flat_next[idx].item())
            h["emitted_ids"].append(h["curr_tok_id"])
            h["curr_token"] = flat_next[idx : idx + 1]
            h["curr_tok_id"] = nxt_id
            h["pos_ids"] = h["pos_ids"] + 1
            end_id = h["end_id"]
            done = len(h["emitted_ids"]) >= h["max_tokens"] or (end_id is not None and nxt_id == int(end_id))
            out.append((nxt_id, done))
        return out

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
        toks: list[int] = []
        ts: list[float] = []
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
        self._ensure_session_resident_or_recompute(sess)
        t0 = time.perf_counter()
        h2d_ms = 0.0

        if not self._is_real_pipeline:
            ctx_dict = {"kv_lens": sess.kv_lens, "ropes": sess.ropes, "past_key_values": sess.cache}
            _cfg_fork = cow_fork_context(ctx_dict, clone_slices=(not self.config.vmm.use_cow_cfg))
            with self.pager.generation_mode() as stall_ms:
                h2d_ms = stall_ms
                gen_img = getattr(self.pipeline, "generate_image", None)
                self._in_mock_dit = True
                try:
                    if self.preempt is not None:
                        with self.preempt.dit_session(hw_key=(height, width)):
                            latent_or_img = (
                                gen_img(prompt, height=height, width=width, num_inference_steps=dit_steps, seed=seed)
                                if callable(gen_img)
                                else None
                            )
                    else:
                        latent_or_img = (
                            gen_img(prompt, height=height, width=width, num_inference_steps=dit_steps, seed=seed)
                            if callable(gen_img)
                            else None
                        )
                finally:
                    self._in_mock_dit = False
            t_vae0 = time.perf_counter()
            bagel = getattr(self.pipeline, "bagel", None)
            vae = getattr(self.pipeline, "vae", None)
            if latent_or_img is not None and bagel is not None and vae is not None and self.config.vmm.use_gpu_loopback:
                if hasattr(latent_or_img, "ndim") and self.budget is not None:
                    sess.last_u8_image = self.budget.scoped_vae_call(
                        decode_latent_to_u8_gpu,
                        bagel,
                        vae,
                        latent_or_img,
                        (height, width),
                        is_decode=True,
                        height=height,
                        width=width,
                    )
            vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
            if save_image_path and latent_or_img is not None and hasattr(latent_or_img, "save"):
                Path(save_image_path).parent.mkdir(parents=True, exist_ok=True)
                latent_or_img.save(save_image_path)
                sess.last_image_path = save_image_path
            return {
                "status": "ok",
                "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "h2d_weight_ms": h2d_ms,
                "map_ms": float(self.pager.last_map_ms),
                "missing_frac": float(self.pager.last_missing_frac),
                "vae_ms": vae_ms,
                "kv_bytes": max(4096, sess.cache.logical_bytes()),
                "image_path": sess.last_image_path,
            }

        import torch
        from PIL import Image

        dev = self._device()
        dev_type = getattr(dev, "type", "cpu")
        is_cuda = dev_type == "cuda"
        use_cow = bool(self.config.vmm.use_cow_cfg)

        main_ctx = {"kv_lens": list(sess.kv_lens), "ropes": list(sess.ropes), "past_key_values": sess.cache}
        had_history = sess.cache.seq_len() > 0 or bool(image_paths) or bool(use_prev_image)

        if self.budget is not None:
            self.budget.pin_acquire(ctx_id)
        try:
            # Inject conditioning images (handles scoped VAE encode + expert residency inside `_update_image_ctx`).
            if image_paths or use_prev_image:
                self._inject_turn_images(
                    sess,
                    main_ctx,
                    image_paths=image_paths,
                    use_prev_image=use_prev_image,
                    update_vae=True,
                    update_vit=True,
                )

            # Fork CFG text branch BEFORE appending this turn's prompt (shares visual/history prefix zero-copy).
            cfg_text_ctx = None
            if main_ctx["past_key_values"].seq_len() > 0:
                cfg_text_ctx = cow_fork_context(
                    main_ctx, cache_factory=self._new_aux_cache, clone_slices=(not use_cow)
                )

            self._update_text_ctx(main_ctx, prompt)
            if self.config.vmm.kv_eviction_mode in ("cost_aware", "recompute"):
                sess.replay_events.append({"kind": "text", "text": prompt})
            sess.kv_lens, sess.ropes = main_ctx["kv_lens"], main_ctx["ropes"]

            # CFG image branch: prompt-only context (or CoW fork if no prior visual history).
            if (not had_history) and main_ctx["past_key_values"].seq_len() > 0:
                cfg_img_ctx = cow_fork_context(
                    main_ctx, cache_factory=self._new_aux_cache, clone_slices=(not use_cow)
                )
            else:
                cfg_img_ctx = {"kv_lens": [0], "ropes": [0], "past_key_values": self._new_aux_cache(self.num_dit_layers())}
                self._update_text_ctx(cfg_img_ctx, prompt)

            sampling = make_sampling_params(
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
            sampling.past_key_values = main_ctx["past_key_values"]
            sampling.kv_metadata = {"ropes": main_ctx["ropes"], "image_shape": [int(height), int(width)]}
            if cfg_text_ctx is not None and cfg_text_ctx["past_key_values"].seq_len() > 0:
                sampling.cfg_text_past_key_values = cfg_text_ctx["past_key_values"]
                sampling.cfg_text_kv_metadata = {"ropes": cfg_text_ctx["ropes"], "image_shape": [int(height), int(width)]}
            if cfg_img_ctx is not None and cfg_img_ctx["past_key_values"].seq_len() > 0:
                sampling.cfg_img_past_key_values = cfg_img_ctx["past_key_values"]
                sampling.cfg_img_kv_metadata = {"ropes": cfg_img_ctx["ropes"], "image_shape": [int(height), int(width)]}

            assert self.interceptor is not None
            if self.budget is not None and self.budget.is_quota_constrained:
                self.budget.flush_torch_cache()
            with torch.inference_mode():
                prep = self.pipeline._forward_single(
                    {"prompt": prompt, "modalities": ["image"]}, sampling, prepare_only=True
                )
                gp, img_shape = prep["gen_params"], prep["image_shape"]
                with self.interceptor.generation_session(
                    pager=self.pager,
                    use_cfg_patch=use_cow,
                    preempt=self.preempt,
                    hw_key=(int(img_shape[0]), int(img_shape[1])),
                    reset_cfg_stats=True,
                ) as gen_h2d_ms:
                    h2d_ms += float(gen_h2d_ms)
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

                # Release temporary CFG branch wrappers before VAE decode.
                del cfg_text_ctx, cfg_img_ctx, prep

                t_vae0 = time.perf_counter()
                latent0 = latents[0]
                if self.config.vmm.use_gpu_loopback:
                    def _decode_u8() -> Any:
                        with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                            return decode_latent_to_u8_gpu(
                                self.pipeline.bagel, self.pipeline.vae, latent0, (int(img_shape[0]), int(img_shape[1]))
                            )

                    img_u8 = (
                        self.budget.scoped_vae_call(
                            _decode_u8, is_decode=True, height=int(img_shape[0]), width=int(img_shape[1])
                        )
                        if self.budget is not None
                        else _decode_u8()
                    )
                    sess.last_u8_image = img_u8
                    if save_image_path:
                        pil_img = Image.fromarray(img_u8.permute(1, 2, 0).contiguous().cpu().numpy())
                        sess.last_pil_image = pil_img
                        Path(save_image_path).parent.mkdir(parents=True, exist_ok=True)
                        pil_img.save(save_image_path)
                        sess.last_image_path = save_image_path
                else:
                    def _decode_pil() -> Any:
                        with torch.autocast(device_type=dev_type, enabled=is_cuda, dtype=torch.bfloat16):
                            return self.pipeline._decode_image_from_latent(
                                self.pipeline.bagel, self.pipeline.vae, latent0, img_shape
                            )

                    pil_out = (
                        self.budget.scoped_vae_call(
                            _decode_pil, is_decode=True, height=int(img_shape[0]), width=int(img_shape[1])
                        )
                        if self.budget is not None
                        else _decode_pil()
                    )
                    if isinstance(pil_out, (list, tuple)) and pil_out:
                        pil_out = pil_out[0]
                    sess.last_pil_image = pil_out
                    sess.last_u8_image = None
                    if save_image_path and pil_out is not None and hasattr(pil_out, "save"):
                        Path(save_image_path).parent.mkdir(parents=True, exist_ok=True)
                        pil_out.save(save_image_path)
                        sess.last_image_path = save_image_path

                if is_cuda:
                    torch.cuda.current_stream(dev).synchronize()
                vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
        finally:
            if self.budget is not None:
                self.budget.pin_release(ctx_id)

        return {
            "status": "ok",
            "dit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "h2d_weight_ms": round(h2d_ms, 2),
            "map_ms": float(self.pager.last_map_ms),
            "missing_frac": float(self.pager.last_missing_frac),
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, sess.cache.logical_bytes()),
            "image_path": sess.last_image_path,
            "cfg_merge_calls": int(self.interceptor.merge_calls) if self.interceptor else 0,
            "cfg_shared_attn_calls": int(self.interceptor.shared_attn_calls) if self.interceptor else 0,
            "cfg_shared_prefix_len": int(self.interceptor.max_shared_prefix_len) if self.interceptor else 0,
        }

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]:
        sess = self._get_session(ctx_id)
        self._ensure_session_resident_or_recompute(sess)
        raw, meta = pack_bagel_kv_context(sess.cache, sess.kv_lens, sess.ropes)
        if release_after_pack:
            self.release_context(ctx_id)
        return raw, meta

    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None:
        sess = self._get_session(new_ctx_id)
        sess.kv_lens, sess.ropes = unpack_bagel_kv_context(raw, meta, sess.cache, device=self._device())

    def prepare_stream_send(self, ctx_id: str) -> tuple[dict[str, Any], list[Any]]:
        """Pin `ctx_id` (without forcing H2D swap-in if host-swapped) and export zero-copy chunk views."""
        sess = self._get_session(ctx_id)
        if sess.dropped_for_recompute:
            self._ensure_session_resident_or_recompute(sess)
        was_swapped = bool(sess.cache.is_swapped)
        if self.budget is not None:
            self.budget.pin_acquire(ctx_id, direct_swapped=was_swapped)
            if was_swapped:
                with self._lock:
                    self._stream_direct_pins.add(ctx_id)
        else:
            sess.cache.pin_without_swap_in(True)
        layers_meta, views, total_bytes = sess.cache.collect_stream_layer_views()
        meta = {
            "total_bytes": int(total_bytes),
            "logical_bytes": int(total_bytes),
            "num_layers": sess.cache.num_layers,
            "kv_lens": list(sess.kv_lens),
            "ropes": list(sess.ropes),
            "layers": layers_meta,
        }
        return meta, views

    def finish_stream_send(self, ctx_id: str, *, release_ctx: bool = False) -> None:
        with self._lock:
            was_direct = ctx_id in self._stream_direct_pins
            self._stream_direct_pins.discard(ctx_id)
        if self.budget is not None:
            self.budget.pin_release(ctx_id, direct_swapped=was_direct)
        else:
            with self._lock:
                sess = self._sessions.get(ctx_id)
            if sess is not None:
                sess.cache.set_pinned(False)
        if release_ctx:
            self.release_context(ctx_id)
            if self.budget is not None:
                self.budget.unregister_cache(ctx_id)

    def prepare_stream_recv(self, new_ctx_id: str, meta: dict[str, Any]) -> tuple[_BagelSessionState, list[Any]]:
        """Pre-allocate destination Arena-1 VA views for direct chunked NCCL receive."""
        del new_ctx_id
        import torch

        num_layers = int(meta.get("num_layers", self.num_dit_layers()))
        base_cls = resolve_bagel_types().naive_cache_cls
        cache = VmmKvCache.create_compat(base_cls, num_layers, vmm=self.vmm)
        views: list[Any] = []
        try:
            for lidx, entry in enumerate(meta.get("layers") or ()):
                if entry is None:
                    continue
                dt = getattr(torch, str(entry["dtype"]))
                k_t = cache.prealloc_layer_tensor("k", lidx, entry["k_shape"], dt)
                v_t = cache.prealloc_layer_tensor("v", lidx, entry["v_shape"], dt)
                views.append(k_t.view(torch.uint8).reshape(-1))
                views.append(v_t.view(torch.uint8).reshape(-1))
        except BaseException:
            cache.close()
            raise
        partial = _BagelSessionState(
            cache=cache,
            kv_lens=list(meta.get("kv_lens") or [0]),
            ropes=list(meta.get("ropes") or [0]),
        )
        return partial, views

    def commit_stream_recv(self, new_ctx_id: str, partial: _BagelSessionState, meta: dict[str, Any]) -> int:
        with self._lock:
            old = self._sessions.pop(new_ctx_id, None)
            self._sessions[new_ctx_id] = partial
        if old is not None:
            old.cache.close()
        if self.budget is not None:
            self.budget.register_cache(
                new_ctx_id, partial.cache, evict_cb=lambda _s=partial: self._evict_session_on_pressure(_s)
            )
        return int(meta.get("logical_bytes", partial.cache.logical_bytes()))

    def abort_stream_recv(self, new_ctx_id: str, partial: _BagelSessionState) -> None:
        del new_ctx_id
        partial.cache.close()

    def mark_thinking(self, ctx_id: str) -> None:
        with self._lock:
            sess = self._sessions.get(ctx_id)
        if sess is None:
            return
        if self.config.vmm.kv_eviction_mode == "recompute":
            sess.cache.truncate(0)
            sess.kv_lens, sess.ropes = [0], [0]
            sess.dropped_for_recompute = True
        else:
            # Demand-driven Arena-1 eviction: mark regions evictable without eager PCIe swap.
            sess.cache.mark_thinking()

    def release_context(self, ctx_id: str) -> None:
        with self._lock:
            sess = self._sessions.pop(ctx_id, None)
        if sess is not None:
            sess.cache.close()

    def peak_reserved_mib(self) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_reserved(self.device_index) / MIB, 2)
        except Exception:
            pass
        return 0.0

    def close(self) -> None:
        if self.interceptor is not None:
            self.interceptor.uninstall()
        for h in self._layer_hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._layer_hooks.clear()
        with self._lock:
            for sess in self._sessions.values():
                sess.cache.close()
            self._sessions.clear()
        self.pager.close()
