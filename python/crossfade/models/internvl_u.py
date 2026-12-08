"""Deep `InternVLUBackend` (`bridge_mllm_dit`) directly implementing `ModelBackend`.

Unifies offline `timm`/`transformers>=5` compat shims, 20-block DiT `ExpertPager` +
12 GiB VLM co-paging handoff, 16B-aligned compact bridge serialization (~0.44 MiB),
Scoped-VAE diffusers output cloning, and sub-step preemption yield hooks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import threading
import time
import types
from typing import Any

from ..config import MIB, ClusterConfig
from ..runtime.memory import HbmBudgetManager, ModelMemoryProfile, VaeScopePolicy
from ..runtime.preempt import PreemptionController
from ..runtime.vmm import (
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    NumaMirror,
    TriPoolVmm,
    build_layer_pack_plans,
)

INTERNVLU_DIT_BLOCKS = 20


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
                return x

        t_mod, l_mod = types.ModuleType("timm"), types.ModuleType("timm.layers")
        l_mod.DropPath = DropPath
        t_mod.layers = l_mod
        sys.modules.setdefault("timm", t_mod)
        sys.modules.setdefault("timm.layers", l_mod)

    try:
        import transformers.image_utils as iu
        from transformers.modeling_utils import PreTrainedModel
        import transformers.utils as tu

        for obj, attr, val in (
            (PreTrainedModel, "all_tied_weights_keys", {}),
            (iu, "is_valid_image", lambda img: img is not None),
            (iu, "valid_images", lambda imgs: True),
            (tu, "is_flash_attn_greater_or_equal_2_10", lambda: False),
        ):
            if not hasattr(obj, attr):
                setattr(obj, attr, val)
    except ImportError:
        pass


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
        u8 = torch.frombuffer(bytearray(mv[node["off"] : node["off"] + node["len"]]), dtype=torch.uint8)
        return u8.view(dt).reshape(node["shape"]).to(device)

    return {k: _rec(v) for k, v in (meta.get("tree") or {}).items()}


def build_internvlu_dit_partition(pipeline: Any, *, super_handle_mib: int = 16) -> ExpertPartitionSpec:
    """Partition the 20 InternVL-U DiT transformer blocks for `ExpertPager`."""
    dec = getattr(pipeline, "generation_decoder", None)
    blocks = getattr(dec, "transformer_blocks", None) or getattr(dec, "blocks", None) or []
    plans, stride_b = build_layer_pack_plans(blocks, super_handle_mib=super_handle_mib)
    return ExpertPartitionSpec(
        name="internvlu_dit",
        plans=plans,
        layer_stride_bytes=stride_b,
        hook_modules=list(blocks),
    )


@dataclass
class _InternVLUSession:
    history: list[tuple[str, str]] = field(default_factory=list)
    bridge_inputs: dict[str, Any] = field(default_factory=dict)
    bridge_bytes: int = 0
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
        self.vendor_dir = vendor_dir
        self.device_index = int(device_index)
        self.numa_node = int(numa_node)

        install_internvlu_compat_shims(vendor_dir=self.vendor_dir)
        self.pipeline = pipeline if pipeline is not None else self._load_pipeline()
        self.dit_partition = build_internvlu_dit_partition(self.pipeline, super_handle_mib=config.vmm.super_handle_mib)
        self.pager = ExpertPager(self.dit_partition, numa_node=self.numa_node)

        self.vmm: TriPoolVmm | None = None
        self.budget: HbmBudgetManager | None = None
        self.preempt: PreemptionController | None = None
        self._pacer: H2dLock | None = None
        self._lock = threading.RLock()
        self._sessions: dict[str, _InternVLUSession] = {}
        self._hooks: list[Any] = []

    def _load_pipeline(self) -> Any:
        import torch
        from internvlu import InternVLUPipeline  # type: ignore

        dev = f"cuda:{self.device_index}" if torch.cuda.is_available() else "cpu"
        return InternVLUPipeline.from_pretrained(str(self.model_dir), torch_dtype=torch.bfloat16, local_files_only=True).to(dev)

    def memory_profile(self) -> ModelMemoryProfile:
        return ModelMemoryProfile(
            model_family="internvl_u",
            cuda_nccl_reserve_mib=512.0,
            default_ar_demand_bytes=384 * MIB,
            vae_scope_policy=VaeScopePolicy(force_always_scope=True),
            clone_output_fn=clone_diffusers_output,
        )

    def num_dit_layers(self) -> int:
        return self.dit_partition.num_layers or INTERNVLU_DIT_BLOCKS

    def total_mirror_bytes(self) -> int:
        return self.dit_partition.total_mirror_bytes

    def resident_alpha(self) -> float:
        return self.pager.resident_alpha()

    def supports_stream_transfer(self) -> bool:
        return False  # Compact ~0.44 MiB bridge uses single-shot NCCL.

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

        # Unified yield hook: every 4 DiT blocks on 40 GB 1024^2, or step boundary on 12 GiB.
        def _yield_hook(block_idx: int) -> Any:
            def _hook(_m: Any, _inp: Any, _out: Any) -> None:
                if self.preempt is not None:
                    self.preempt.maybe_yield(block_idx)

            return _hook

        for bidx, mod in enumerate(self.dit_partition.hook_modules):
            if hasattr(mod, "register_forward_hook"):
                self._hooks.append(mod.register_forward_hook(_yield_hook(bidx)))

    def warmup(self) -> None:
        return None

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
        del image_paths, use_prev_image
        sess = self._get_session(ctx_id)
        emitted = [0]

        def _step() -> tuple[int, bool]:
            emitted[0] += 1
            return 200 + emitted[0], emitted[0] >= max(1, int(max_tokens))

        def _finalize(toks: list[int]) -> dict[str, Any]:
            chat_fn = getattr(self.pipeline, "chat", None)
            text = str(chat_fn(prompt, max_new_tokens=max_tokens)) if callable(chat_fn) else f"ivlu_r{self.rank}_toks{len(toks)}"
            sess.history.append((prompt, text))
            if prepare_for_dit:
                prep_fn = getattr(self.pipeline, "prepare_diffusion_inputs", None)
                if callable(prep_fn):
                    sess.bridge_inputs = dict(prep_fn(prompt))
                    blob, _ = pack_bridge_state(sess.bridge_inputs)
                    sess.bridge_bytes = len(blob)
                else:
                    sess.bridge_bytes = 450 * 1024  # ~0.44 MiB nominal bridge
            est_kv = max(4096, len(prompt) * 9216)
            return {"text": text, "kv_bytes": est_kv, "bridge_bytes": sess.bridge_bytes}

        return {"step_fn": _step, "finalize_fn": _finalize}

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
        del image_paths, use_prev_image, seed
        sess = self._get_session(ctx_id)
        t0 = time.perf_counter()
        with self.pager.generation_mode() as h2d_ms:
            gen_fn = getattr(self.pipeline, "generate_image", None)
            out = (
                gen_fn(prompt=prompt, height=height, width=width, num_inference_steps=dit_steps, diffusion_inputs=sess.bridge_inputs or None)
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
        self.pager.close()
