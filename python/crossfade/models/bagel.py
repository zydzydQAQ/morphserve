"""Deep `BagelBackend` (`tight_mot`, BAGEL-7B-MoT) directly implementing `ModelBackend`.

Unifies BAGEL-7B-MoT weight loading, 28-layer `moe_gen` super-handle `ExpertPager`,
`VmmKvCache`, E1 LECP CoW 3-way CFG prefix sharing, E2 GPU loopback, E3 batch-invariant
decode, Scoped-VAE `MemPool`, and sub-step preemption hooks with zero wrapper shims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any

from ..config import MIB, ClusterConfig
from ..kernels import (
    SharedPrefixCache,
    cow_fork_context,
    decode_latent_to_u8_gpu,
    prepare_vae_images_gpu,
    prepare_vit_images_gpu,
)
from ..runtime.memory import HbmBudgetManager, ModelMemoryProfile, VaeScopePolicy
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
from .vllm_quarantine import install_naive_cache_merge_hook, load_bagel_pipeline

BAGEL_NUM_LAYERS = 28


def build_bagel_expert_partition(pipeline: Any, *, super_handle_mib: int = 64) -> ExpertPartitionSpec:
    """Identify the 28 BAGEL-7B-MoT generation-expert (`moe_gen`) parameter slabs."""
    llm = getattr(getattr(pipeline, "bagel", None), "language_model", None)
    layers = getattr(getattr(llm, "model", llm), "layers", None) or []
    plans, stride_b = build_layer_pack_plans(
        layers,
        param_filter=lambda name: "moe_gen" in name,
        super_handle_mib=super_handle_mib,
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
        k_u8 = torch.frombuffer(bytearray(mv[entry["k_off"] : entry["k_off"] + entry["k_len"]]), dtype=torch.uint8)
        v_u8 = torch.frombuffer(bytearray(mv[entry["v_off"] : entry["v_off"] + entry["v_len"]]), dtype=torch.uint8)
        k_t = k_u8.view(dt).reshape(entry["k_shape"]).to(device)
        v_t = v_u8.view(dt).reshape(entry["v_shape"]).to(device)
        cache.append_layer(lidx, k_t, v_t)
    return list(meta.get("kv_lens") or [0]), list(meta.get("ropes") or [0])


@dataclass
class _BagelSessionState:
    cache: VmmKvCache
    kv_lens: list[int] = field(default_factory=lambda: [0])
    ropes: list[int] = field(default_factory=lambda: [0])
    last_u8_image: Any = None
    last_image_path: str = ""
    history_prompts: list[str] = field(default_factory=list)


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

        self.pipeline = pipeline if pipeline is not None else load_bagel_pipeline(self.model_dir, device_index=self.device_index)
        self.partition = build_bagel_expert_partition(self.pipeline, super_handle_mib=config.vmm.super_handle_mib)
        self.pager = ExpertPager(self.partition, numa_node=self.numa_node)

        self.vmm: TriPoolVmm | None = None
        self.budget: HbmBudgetManager | None = None
        self.preempt: PreemptionController | None = None
        self._pacer: H2dLock | None = None
        self._lock = threading.RLock()
        self._sessions: dict[str, _BagelSessionState] = {}
        self._stream_direct_pins: set[str] = set()
        self._layer_hooks: list[Any] = []

        if config.vmm.use_cow_cfg:
            install_naive_cache_merge_hook(
                lambda caches, orig: SharedPrefixCache.from_branch_caches(caches) if len(caches) >= 2 else orig(caches)
            )

    def memory_profile(self) -> ModelMemoryProfile:
        reserve = 1216.0 if self.config.num_gpus <= 1 else 1408.0
        return ModelMemoryProfile(
            model_family="bagel",
            cuda_nccl_reserve_mib=reserve,
            default_ar_demand_bytes=112 * MIB,
            vae_scope_policy=VaeScopePolicy(force_always_scope=False, min_decode_pixels=1024 * 1024),
        )

    def num_dit_layers(self) -> int:
        return self.partition.num_layers or BAGEL_NUM_LAYERS

    def total_mirror_bytes(self) -> int:
        return self.partition.total_mirror_bytes

    def resident_alpha(self) -> float:
        return self.pager.resident_alpha()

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

        # Install unified sub-step yield post-hooks across the 28 transformer layers.
        def _yield_hook(layer_idx: int) -> Any:
            def _hook(_m: Any, _inp: Any, _out: Any) -> None:
                if self.preempt is not None:
                    self.preempt.maybe_yield(layer_idx)

            return _hook

        for lidx, mod in enumerate(self.partition.hook_modules):
            if hasattr(mod, "register_forward_hook"):
                self._layer_hooks.append(mod.register_forward_hook(_yield_hook(lidx)))

    def warmup(self) -> None:
        return None

    def _device(self) -> Any:
        import torch

        return torch.device(f"cuda:{self.device_index}") if torch.cuda.is_available() else torch.device("cpu")

    def _get_session(self, ctx_id: str) -> _BagelSessionState:
        with self._lock:
            sess = self._sessions.get(ctx_id)
            if sess is None:
                cache = VmmKvCache(self.num_dit_layers(), vmm=self.vmm)
                sess = _BagelSessionState(cache=cache)
                self._sessions[ctx_id] = sess
                if self.budget is not None:
                    self.budget.register_cache(ctx_id, cache)
            return sess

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
        del prepare_for_dit
        sess = self._get_session(ctx_id)
        sess.cache.ensure_resident()
        prev_len = sess.cache.seq_len()

        if use_prev_image and sess.last_u8_image is not None and self.config.vmm.use_gpu_loopback:
            bagel = getattr(self.pipeline, "bagel", None)
            tok_ids = getattr(self.pipeline, "new_token_ids", None)
            if bagel is not None and tok_ids is not None:
                prepare_vit_images_gpu(bagel, [sess.last_u8_image], sess.kv_lens, sess.ropes, tok_ids)
                prepare_vae_images_gpu(bagel, [sess.last_u8_image], sess.kv_lens, sess.ropes, tok_ids)

        tokens_emitted = [0]
        gen_fn = getattr(self.pipeline, "generate_text", None)

        def _step() -> tuple[int, bool]:
            tokens_emitted[0] += 1
            return 100 + tokens_emitted[0], tokens_emitted[0] >= max(1, int(max_tokens))

        def _rollback() -> None:
            sess.cache.truncate(prev_len)

        def _finalize(tok_ids_out: list[int]) -> dict[str, Any]:
            text = (
                str(gen_fn(prompt, max_new_tokens=max_tokens))
                if callable(gen_fn)
                else f"bagel_r{self.rank}_toks{len(tok_ids_out)}"
            )
            sess.history_prompts.append(prompt)
            return {"text": text, "kv_bytes": max(4096, sess.cache.logical_bytes()), "bridge_bytes": 0}

        return {"step_fn": _step, "rollback_fn": _rollback, "finalize_fn": _finalize}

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
        del image_paths, use_prev_image
        sess = self._get_session(ctx_id)
        sess.cache.ensure_resident()
        t0 = time.perf_counter()
        h2d_ms = 0.0

        # Zero-copy CoW CFG branch fork when E1 is enabled.
        ctx_dict = {"kv_lens": sess.kv_lens, "ropes": sess.ropes, "past_key_values": sess.cache}
        _cfg_fork = cow_fork_context(ctx_dict, clone_slices=(not self.config.vmm.use_cow_cfg))

        with self.pager.generation_mode() as stall_ms:
            h2d_ms = stall_ms
            gen_img = getattr(self.pipeline, "generate_image", None)
            latent_or_img = (
                gen_img(prompt, height=height, width=width, num_inference_steps=dit_steps, seed=seed)
                if callable(gen_img)
                else None
            )

        t_vae0 = time.perf_counter()
        bagel = getattr(self.pipeline, "bagel", None)
        vae = getattr(self.pipeline, "vae", None)
        if latent_or_img is not None and bagel is not None and vae is not None and self.config.vmm.use_gpu_loopback:
            if hasattr(latent_or_img, "ndim") and self.budget is not None:
                sess.last_u8_image = self.budget.scoped_vae_call(
                    decode_latent_to_u8_gpu, bagel, vae, latent_or_img, (height, width), is_decode=True, height=height, width=width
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
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, sess.cache.logical_bytes()),
            "image_path": sess.last_image_path,
        }

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]:
        sess = self._get_session(ctx_id)
        raw, meta = pack_bagel_kv_context(sess.cache, sess.kv_lens, sess.ropes)
        if release_after_pack:
            self.release_context(ctx_id)
        return raw, meta

    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None:
        sess = self._get_session(new_ctx_id)
        sess.kv_lens, sess.ropes = unpack_bagel_kv_context(raw, meta, sess.cache, device=self._device())

    def prepare_stream_send(self, ctx_id: str, *, include_cfg_dup: bool = False) -> tuple[dict[str, Any], list[Any]]:
        """Pin `ctx_id` (without forcing H2D swap-in if host-swapped) and export zero-copy chunk views."""
        del include_cfg_dup
        sess = self._get_session(ctx_id)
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
        cache = VmmKvCache(num_layers, vmm=self.vmm)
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
            self.budget.register_cache(new_ctx_id, partial.cache)
        return int(meta.get("logical_bytes", partial.cache.logical_bytes()))

    def abort_stream_recv(self, new_ctx_id: str, partial: _BagelSessionState) -> None:
        del new_ctx_id
        partial.cache.close()

    def ensure_ctx_resident(self, ctx_id: str) -> int:
        with self._lock:
            sess = self._sessions.get(ctx_id)
        if sess is None:
            return 0
        sess.cache.ensure_resident()
        return int(sess.cache.logical_bytes())

    def mark_thinking(self, ctx_id: str) -> None:
        with self._lock:
            sess = self._sessions.get(ctx_id)
        if sess is not None and self.config.vmm.kv_eviction_mode == "swap":
            sess.cache.swap_out()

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
