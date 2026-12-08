"""Deep `InternVLUCPTGAdapter` (`bridge_mllm_dit`) built atop `GpuCPTGAdapterMixin` + `LayerExpertPager`."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
import gc
import inspect
import os
from pathlib import Path
import time
from typing import Any, Callable

from morphserve.vmm import (
    BudgetPlanSpec,
    HbmBudgetCoordinator,
    LayerExpertPager,
    NaiveHostOffloader,
    NumaMemfdMirror,
    TriPoolVMM,
)
from morphserve.worker import DitSloBudgetTracker

from .backend_seam import BackendManifest, RuntimeMemoryHooks, TransferViewLease
from .base import AdapterDeviceProbe, GpuCPTGAdapterMixin, PackedTransferState, is_oom_exception
from .device_probe import GpuDeviceProbe
from .internvl_u_loader import (
    INTERNVLU_VAE_SCOPE_POLICY,
    build_internvlu_decoder_partition,
    build_internvlu_vlm_partition,
    load_internvlu_pipeline,
)

MIB = 1024**2
GIB = 1024**3

try:
    from transformers.generation.streamers import BaseStreamer as _HFBaseStreamer  # type: ignore
except Exception:
    class _HFBaseStreamer:  # type: ignore[no-redef]
        def put(self, value: Any) -> None:
            return None

        def end(self) -> None:
            return None


class _TokenTimingStreamer(_HFBaseStreamer):
    """Lightweight HuggingFace streamer recording wall-clock `perf_counter()` per generated token step."""

    def __init__(self) -> None:
        self.step_timestamps_s: list[float] = []
        self._prompt_skipped = False

    def put(self, value: Any) -> None:
        ndim = int(getattr(value, "ndim", 1))
        shape = getattr(value, "shape", None)
        if not self._prompt_skipped:
            self._prompt_skipped = True
            if ndim >= 2:
                return
        if ndim >= 2 and shape is not None and len(shape) >= 2 and int(shape[-1]) == 0:
            return
        self.step_timestamps_s.append(time.perf_counter())

    def end(self) -> None:
        return None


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


def _estimate_vlm_context_bytes(history: list[tuple[str, str]], prompt: str, num_images: int = 0) -> int:
    text_chars = len(str(prompt)) + sum(len(str(q)) + len(str(a)) for q, a in history)
    est_tokens = max(1, text_chars // 4) + max(0, int(num_images)) * 256
    # InternVL-U Qwen2.5 VLM: 36 layers * 2 * 2 KV heads * 128 head_dim * 2B (bf16) = 36,864 B/tok.
    return max(4096, int(est_tokens) * 36_864)


def compute_internvlu_memory_plan(
    *,
    total_dev_mib: float,
    free_dev_mib: float,
    base_pytorch_alloc_mib: float,
    mirror_bytes: int,
    policy_super_pool_mib: int,
    policy_fine_kv_pool_mib: int,
    super_handle_mib: int = 64,
    allow_vmm_overflow: bool = True,
    gpu_memory_fraction: float | None = None,
    gpu_memory_quota_mib: float | None = None,
) -> dict[str, Any]:
    """Compute physical `TriPoolVMM` + PyTorch budget plan via C++17 `WorkerBudgetPlanner`."""
    from morphserve._core import control_rpc

    return control_rpc(
        "budget.internvlu_plan",
        {
            "total_dev_mib": float(total_dev_mib),
            "free_dev_mib": float(free_dev_mib),
            "base_pytorch_alloc_mib": float(base_pytorch_alloc_mib),
            "mirror_bytes": int(mirror_bytes),
            "policy_super_pool_mib": int(policy_super_pool_mib),
            "policy_fine_kv_pool_mib": int(policy_fine_kv_pool_mib),
            "super_handle_mib": int(super_handle_mib),
            "allow_vmm_overflow": bool(allow_vmm_overflow),
            "gpu_memory_fraction": None if gpu_memory_fraction is None else float(gpu_memory_fraction),
            "gpu_memory_quota_mib": None if gpu_memory_quota_mib is None else float(gpu_memory_quota_mib),
        },
    )


def _clone_diffusers_output(obj: Any) -> Any:
    """Clone tensors inside `diffusers` `BaseOutput` / `DiagonalGaussianDistribution` objects out of Arena-2."""
    import torch

    if torch.is_tensor(obj):
        return obj.clone()
    _DIST_ATTRS = ("parameters", "mean", "logvar", "std", "var")
    if hasattr(obj, "latent_dist"):
        ld = obj.latent_dist
        for attr in _DIST_ATTRS:
            val = getattr(ld, attr, None)
            if torch.is_tensor(val):
                setattr(ld, attr, val.clone())
        if isinstance(obj, dict) and "latent_dist" in obj:
            obj["latent_dist"] = ld
        return obj
    for single_attr in ("sample", "latents"):
        if hasattr(obj, single_attr) and torch.is_tensor(getattr(obj, single_attr)):
            cloned = getattr(obj, single_attr).clone()
            setattr(obj, single_attr, cloned)
            if isinstance(obj, dict) and single_attr in obj:
                obj[single_attr] = cloned
            return obj
    if any(torch.is_tensor(getattr(obj, a, None)) for a in _DIST_ATTRS):
        for attr in _DIST_ATTRS:
            val = getattr(obj, attr, None)
            if torch.is_tensor(val):
                setattr(obj, attr, val.clone())
        return obj
    if isinstance(obj, tuple):
        return tuple(_clone_diffusers_output(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_diffusers_output(x) for x in obj]
    if isinstance(obj, dict):
        if type(obj) is dict:
            return {k: _clone_diffusers_output(v) for k, v in obj.items()}
        for k, v in list(obj.items()):
            cv = _clone_diffusers_output(v)
            obj[k] = cv
            if hasattr(obj, k):
                try:
                    setattr(obj, k, cv)
                except Exception:
                    pass
        return obj
    return obj


_DTYPE_NAME_MAP = {
    "torch.bfloat16": "bfloat16",
    "torch.float16": "float16",
    "torch.float32": "float32",
    "torch.int64": "int64",
    "torch.int32": "int32",
    "torch.bool": "bool",
    "torch.uint8": "uint8",
}


def _bridge_tensor_nbytes(val: Any) -> int:
    import torch

    if val is None:
        return 0
    if torch.is_tensor(val):
        return int(val.numel()) * int(val.element_size())
    if isinstance(val, list):
        return sum(_bridge_tensor_nbytes(x) for x in val)
    if isinstance(val, dict):
        return sum(_bridge_tensor_nbytes(v) for v in val.values())
    return 0


def pack_internvlu_bridge_state(diffusion_inputs: dict[str, Any], device: Any) -> tuple[dict[str, Any], Any]:
    """Pack `InternVL-U` `diffusion_inputs` bridge tensors into a 16B-aligned contiguous `uint8` CUDA tensor."""
    import torch

    chunks: list[Any] = []
    offset = 0
    inline_dtypes = (torch.int64, torch.int32, torch.bool)

    def _rec(val: Any) -> Any:
        nonlocal offset
        if val is None:
            return {"kind": "none"}
        if torch.is_tensor(val):
            raw_dt = str(val.dtype)
            dt_name = _DTYPE_NAME_MAP.get(raw_dt, raw_dt.removeprefix("torch."))
            if val.dtype in inline_dtypes and int(val.numel()) <= 64:
                return {"kind": "inline_tensor", "dtype": dt_name, "shape": list(val.shape), "values": val.detach().cpu().tolist()}
            pad = (-offset) & 15
            if pad > 0:
                chunks.append(torch.zeros((pad,), dtype=torch.uint8, device=device))
                offset += pad
            t_c = val.to(device).contiguous()
            u8 = t_c.view(torch.uint8).reshape(-1)
            nb = int(u8.numel())
            node = {"kind": "tensor", "dtype": dt_name, "shape": list(t_c.shape), "offset": offset, "nbytes": nb}
            if nb > 0:
                chunks.append(u8)
                offset += nb
            return node
        if isinstance(val, list):
            return {"kind": "list", "items": [_rec(x) for x in val]}
        return {"kind": "const", "value": val}

    tree = {k: _rec(v) for k, v in diffusion_inputs.items()}
    flat = torch.cat(chunks, dim=0) if chunks else torch.empty((0,), dtype=torch.uint8, device=device)
    return {"total_bytes": int(flat.numel()), "tree": tree}, flat


def unpack_internvlu_bridge_state(meta: dict[str, Any], flat_u8: Any) -> dict[str, Any]:
    """Reconstruct `InternVL-U` `diffusion_inputs` dictionary from flat `uint8` CUDA/CPU buffer + inline metadata."""
    import torch

    if not torch.is_tensor(flat_u8):
        if isinstance(flat_u8, (bytes, bytearray, memoryview)):
            if len(flat_u8) == 0:
                flat_u8 = torch.empty((0,), dtype=torch.uint8)
            elif callable(getattr(torch, "frombuffer", None)):
                buf = flat_u8 if isinstance(flat_u8, bytearray) else bytearray(flat_u8)
                flat_u8 = torch.frombuffer(buf, dtype=torch.uint8).clone()
            else:
                flat_u8 = torch.tensor(list(bytes(flat_u8)), dtype=torch.uint8)
        else:
            flat_u8 = torch.as_tensor(flat_u8, dtype=torch.uint8)

    expected_total = int(meta.get("total_bytes", 0))
    actual_total = int(flat_u8.numel()) if hasattr(flat_u8, "numel") else len(flat_u8)
    if actual_total < expected_total:
        raise ValueError(f"InternVL-U bridge payload truncated: got {actual_total} < expected {expected_total} bytes")

    def _dec(node: dict[str, Any]) -> Any:
        kind = node["kind"]
        if kind == "none":
            return None
        if kind == "inline_tensor":
            return torch.tensor(node["values"], dtype=getattr(torch, node["dtype"]), device=flat_u8.device).reshape(node["shape"])
        if kind == "tensor":
            dt = getattr(torch, node["dtype"])
            nb, off = int(node["nbytes"]), int(node["offset"])
            if nb == 0:
                return torch.empty(node["shape"], dtype=dt, device=flat_u8.device)
            return flat_u8[off : off + nb].clone().view(dt).reshape(node["shape"])
        if kind == "list":
            return [_dec(x) for x in node["items"]]
        return node["value"]

    return {k: _dec(v) for k, v in meta["tree"].items()}


def _trim_internvlu_generated_tokens(seq: Any, tokenizer: Any) -> list[int]:
    """Strip right-padded PAD/EOS/`<|im_end|>`/`<img>` tokens so batch length never distorts `tpots_ms`."""
    raw_ids = [int(x) for x in (seq.detach().cpu().tolist() if hasattr(seq, "detach") else list(seq))]
    if not raw_ids:
        return []
    stop_ids: set[int] = set()
    pad_id: int | None = None
    if tokenizer is not None:
        raw_pad = getattr(tokenizer, "pad_token_id", None)
        if isinstance(raw_pad, int) and raw_pad >= 0:
            pad_id = int(raw_pad)
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        for eid in (raw_eos if isinstance(raw_eos, (list, tuple, set)) else (raw_eos,)):
            if isinstance(eid, int) and eid >= 0:
                stop_ids.add(int(eid))
        conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if callable(conv_fn):
            for tok_str in ("<|im_end|>", "<|endoftext|>", "<img>"):
                try:
                    tid = conv_fn(tok_str)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    stop_ids.add(int(tid))

    non_pad_stops = stop_ids - ({pad_id} if pad_id is not None else set())
    trimmed = raw_ids
    for idx, tid in enumerate(raw_ids):
        if tid in non_pad_stops:
            trimmed = raw_ids[: idx + 1]
            break
    if pad_id is not None:
        while len(trimmed) > 1 and trimmed[-1] == pad_id:
            trimmed.pop()
    return trimmed


def _resolve_internvlu_cuda_reserve_mib(num_gpus: int, *, use_tripool_vmm: bool) -> float:
    import morphserve._core as _core_mod

    return float(_core_mod.internvlu_quota_cuda_reserve_mib(int(num_gpus), use_tripool_vmm=bool(use_tripool_vmm)))


def _internvlu_budget_plan_spec(policy: Any | None) -> BudgetPlanSpec:
    if policy is None:
        return BudgetPlanSpec(
            cuda_reserve_fn=_resolve_internvlu_cuda_reserve_mib,
            precomputed_plan_fn=compute_internvlu_memory_plan,
        )
    use_precomputed = bool(getattr(policy, "use_tripool_vmm", False)) and not bool(getattr(policy, "kv_vmm_only", False))
    return BudgetPlanSpec.from_policy(
        policy,
        cuda_reserve_fn=_resolve_internvlu_cuda_reserve_mib,
        precomputed_plan_fn=(compute_internvlu_memory_plan if use_precomputed else None),
    )


class _InternVLUAdapterDeviceProbe(AdapterDeviceProbe):
    """Dynamic `GpuDeviceProbe` for `InternVLUCPTGAdapter` honoring injected probes and test overrides."""


class InternVLUCPTGAdapter(GpuCPTGAdapterMixin):
    """Production `InternVL-U` (`bridge_mllm_dit`) adapter running inside `MorphServeClusterEngine`."""

    architecture = "bridge_mllm_dit"

    def __init__(
        self,
        rank: int,
        policy: Any,
        model_dir: Path | str | None = None,
        bench_root: Path | str | None = None,
        numa_node: int = 0,
        *,
        pipeline: Any | None = None,
        device: Any | None = None,
        device_index: int | None = None,
        cuda_probe: GpuDeviceProbe | None = None,
        _skip_partition_init: bool = False,
    ) -> None:
        self.rank = int(rank)
        eff_dev_idx = self.rank if device_index is None else device_index
        if device_index is None and cuda_probe is not None:
            eff_dev_idx = int(cuda_probe.device_index)
        self.cuda_device_index = int(eff_dev_idx)
        self.policy = policy
        self.model_dir = Path(model_dir) if model_dir is not None else Path(".")
        self.bench_root = Path(bench_root) if bench_root is not None else Path(".")
        self.numa_node = int(numa_node)
        self.role = policy.role_of(self.rank)
        self._init_gpu_lifecycle_state()
        self._cuda_probe = cuda_probe
        self.vlm_pager: LayerExpertPager | None = None
        self.vlm_naive_offloader: NaiveHostOffloader | None = None
        self._transient_expert_reloads = 0
        self._transient_expert_reload_layers = 0
        self._call_sig_cache: dict[str, tuple[Any, Any]] = {}
        eff_device = cuda_probe.device if (device is None and cuda_probe is not None) else device
        self.device = self._resolve_gpu_device(eff_device, pipeline)
        self._budget_is_external = False
        self.budget: HbmBudgetCoordinator = HbmBudgetCoordinator(
            probe=_InternVLUAdapterDeviceProbe(self),
            plan_spec=_internvlu_budget_plan_spec(policy),
            vae_scope_policy=INTERNVLU_VAE_SCOPE_POLICY,
            update_hwm_cb=lambda: self._update_hwm(),
            vmm_factory=lambda **kw: TriPoolVMM(**kw),
        )

        is_static_fission = policy.routing_mode in ("static_nccl_fission", "twostage_shm")
        raw_frac = getattr(policy, "gpu_memory_fraction", None)
        raw_quota = getattr(policy, "gpu_memory_quota_mib", None)
        self._quota_constrained = bool(
            (raw_quota is not None and float(raw_quota) > 0.0) or (raw_frac is not None and float(raw_frac) < 0.999)
        )
        copage_vlm = bool((not is_static_fission) and policy.use_tripool_vmm and policy.use_expert_pager and self._quota_constrained)
        naive_offload_vlm = bool((not is_static_fission) and policy.use_naive_offload and self._quota_constrained)

        if pipeline is not None:
            self.pipe = pipeline
        else:
            if self._is_cuda_device():
                if raw_frac is not None and (raw_quota is None or float(raw_quota) <= 0.0):
                    self.budget.set_baseline_memory_fraction(float(raw_frac), apply_now=True)
                elif raw_frac is not None or (raw_quota is not None and float(raw_quota) > 0.0):
                    self.budget.apply_load_quota_fraction()
            vendor_p = Path(policy.vendor_dir) if getattr(policy, "vendor_dir", None) else None
            self.pipe = load_internvlu_pipeline(
                self.model_dir,
                vendor_dir=vendor_p,
                device_index=self.cuda_device_index,
                defer_decoder_gpu=bool(policy.use_expert_pager or policy.use_naive_offload or (is_static_fission and self.role == "und")),
                defer_vlm_gpu=bool(copage_vlm or naive_offload_vlm),
                drop_vlm_on_load=bool(is_static_fission and self.role == "gen"),
                drop_vae_on_load=bool(is_static_fission and self.role == "und"),
            )

        if (not _skip_partition_init) and getattr(self.pipe, "generation_decoder", None) is not None:
            dec_spec = build_internvlu_decoder_partition(
                self.pipe,
                super_handle_mib=policy.super_handle_mib,
                wrap_vae=bool(policy.use_scoped_vae and self._quota_constrained),
                install_module_hooks=bool(self._quota_constrained),
                vae_encode_restore="none",
                vae_output_cloner=_clone_diffusers_output,
            )
            self.num_expert_layers = dec_spec.num_layers
            self.bind_expert_partition(dec_spec, drop_for_fission=(self.role == "und"), vae_output_cloner=_clone_diffusers_output)
            if copage_vlm and self.pager is not None and getattr(self.pipe, "vlm", None) is not None:
                use_topo_vlm = bool(
                    str(policy.routing_mode) == "dual_path"
                    and (
                        getattr(policy, "enable_topological_copaging", None) is True
                        or (
                            getattr(policy, "enable_topological_copaging", None) is None
                            and os.environ.get("MORPHSERVE_ENABLE_TOPOLOGICAL_COPAGING", "1").strip().lower() not in ("0", "false", "no")
                        )
                    )
                )
                vlm_spec = build_internvlu_vlm_partition(
                    self.pipe,
                    super_handle_mib=policy.super_handle_mib,
                    install_module_hooks=False,
                    topological_variable_stride=use_topo_vlm,
                )
                self.vlm_pager = LayerExpertPager(vlm_spec, numa_node=self.numa_node, budget_coordinator=self.budget)
            elif naive_offload_vlm and self.naive_offloader is not None and getattr(self.pipe, "vlm", None) is not None:
                vlm_spec = build_internvlu_vlm_partition(
                    self.pipe,
                    super_handle_mib=policy.super_handle_mib,
                    install_module_hooks=False,
                    topological_variable_stride=False,
                )
                self.vlm_naive_offloader = NaiveHostOffloader(vlm_spec, device=self.device, budget_coordinator=self.budget)
                self._update_hwm()
                self.vlm_naive_offloader.offload_to_cpu()
        else:
            self.num_expert_layers = 20

    def _ensure_budget(self) -> HbmBudgetCoordinator:
        budget = getattr(self, "budget", None)
        if budget is None:
            pol = getattr(self, "policy", None)
            budget = HbmBudgetCoordinator(
                probe=_InternVLUAdapterDeviceProbe(self),
                plan_spec=_internvlu_budget_plan_spec(pol),
                vae_scope_policy=INTERNVLU_VAE_SCOPE_POLICY,
                update_hwm_cb=lambda: self._update_hwm(),
                vmm_factory=lambda **kw: TriPoolVMM(**kw),
            )
            self.budget = budget
        return budget

    def _sync_budget(self) -> HbmBudgetCoordinator:
        budget = self._ensure_budget()
        if bool(getattr(self, "_budget_is_external", False)):
            return budget
        mem_plan = getattr(self, "_memory_plan", None)
        budget.sync_runtime_state(
            vmm=getattr(self, "vmm", None),
            pager=getattr(self, "pager", None),
            secondary_pager=getattr(self, "vlm_pager", None),
            quota_constrained=bool(getattr(self, "_quota_constrained", False)),
            memory_plan=mem_plan if isinstance(mem_plan, dict) else None,
            vmm_initial_pool_mib=float(getattr(self, "_vmm_initial_pool_mib", 0.0) or 0.0),
        )
        pol = getattr(self, "policy", None)
        if pol is not None:
            budget.plan_spec = _internvlu_budget_plan_spec(pol)
        return budget

    @property
    def total_mirror_bytes(self) -> int:
        return (self.pager.total_mirror_bytes if self.pager is not None else 0) + (
            self.vlm_pager.total_mirror_bytes if self.vlm_pager is not None else 0
        )

    @property
    def max_stage_mirror_bytes(self) -> int:
        return max(
            self.pager.total_mirror_bytes if self.pager is not None else 0,
            self.vlm_pager.total_mirror_bytes if self.vlm_pager is not None else 0,
        )

    def attach_expert_mirror(self, shared_mirror: NumaMemfdMirror | None, populate: bool = True) -> None:
        if self.pager is None:
            return
        if shared_mirror is not None:
            self.pager.offload_to_shared_mirror(shared_mirror, populate=populate, mirror_offset=0)
            if self.vlm_pager is not None:
                self.vlm_pager.offload_to_shared_mirror(shared_mirror, populate=populate, mirror_offset=self.pager.total_mirror_bytes)
        else:
            self.pager.offload_to_host_mirror()
            if self.vlm_pager is not None:
                self.vlm_pager.offload_to_host_mirror()

    def _get_cached_call_params(self, cache_key: str, fn: Any) -> Any:
        cache = self.__dict__.get("_call_sig_cache")
        if cache is None:
            cache = {}
            self._call_sig_cache = cache
        hit = cache.get(cache_key)
        if hit is not None and hit[0] is fn:
            return hit[1]
        params = inspect.signature(fn).parameters
        cache[cache_key] = (fn, params)
        return params

    def available_kv_bytes(self, *, for_dit: bool = False) -> int:
        if self.vmm is None and not self._is_cuda_device():
            return 0
        avail = self._sync_budget().available_kv_bytes(for_dit=for_dit)
        raw_quota_mib = getattr(self.policy, "gpu_memory_quota_mib", None)
        if self.vmm is None and raw_quota_mib is not None and float(raw_quota_mib) > 0.0:
            return max(0, avail - 256 * MIB)
        return avail

    def _check_graceful_admission_dit(self, gh: int, gw: int) -> str | None:
        if not bool(getattr(self.policy, "enable_graceful_admission_control", False)):
            return None
        req_bytes = (3072 if max(int(gh), int(gw)) >= 1024 else 1280) * MIB
        if self._is_cuda_device() or self.vmm is not None:
            avail_b = self.available_kv_bytes(for_dit=True)
            if avail_b < req_bytes:
                return (
                    f"admission_rejected_vram_quota: internvlu_dit_{max(gh, gw)}px "
                    f"req={req_bytes // MIB}MiB > avail={avail_b // MIB}MiB"
                )
        return None

    def bind_runtime_resources(self, pacer: Any | None = None) -> dict[str, Any]:
        self.pacer = pacer
        gc.collect()
        budget = self._sync_budget()
        probe = budget.probe
        is_cuda = self._is_cuda_device()
        if is_cuda:
            if getattr(self, "_cuda_probe", None) is None:
                self._ensure_nvml_poller()
            budget.release_torch_cache("internvlu_bind_runtime_resources")
            free_b, total_b = probe.mem_get_info()
            total_dev_mib, free_dev_mib = float(total_b / MIB), float(free_b / MIB)
            base_pt_mib = float(probe.memory_allocated() / MIB)
        else:
            total_dev_mib, free_dev_mib, base_pt_mib = 40_960.0, 32_768.0, 0.0

        if self.policy.use_tripool_vmm and not bool(getattr(self.policy, "kv_vmm_only", False)):
            plan = compute_internvlu_memory_plan(
                total_dev_mib=total_dev_mib,
                free_dev_mib=free_dev_mib,
                base_pytorch_alloc_mib=base_pt_mib,
                mirror_bytes=self.max_stage_mirror_bytes,
                policy_super_pool_mib=int(self.policy.super_pool_mib),
                policy_fine_kv_pool_mib=int(self.policy.fine_kv_pool_mib),
                super_handle_mib=int(self.policy.super_handle_mib),
                allow_vmm_overflow=bool(self.policy.allow_vmm_overflow),
                gpu_memory_fraction=getattr(self.policy, "gpu_memory_fraction", None),
                gpu_memory_quota_mib=getattr(self.policy, "gpu_memory_quota_mib", None),
            )
            self._memory_plan = plan
            self._quota_constrained = bool(plan["quota_constrained"])
            if plan["pytorch_memory_fraction"] is not None:
                budget.set_baseline_memory_fraction(float(plan["pytorch_memory_fraction"]), apply_now=is_cuda)
            lazy_d2d = bool(
                self.pager is not None
                and self.vlm_pager is None
                and bool(plan["allow_overflow"])
                and callable(getattr(self.pager, "needs_lazy_d2d_migration", None))
                and self.pager.needs_lazy_d2d_migration()
            )
            self._vmm_initial_pool_mib = float(plan["vmm_physical_pool_mib"])
            self.vmm = TriPoolVMM(
                device=self.cuda_device_index,
                super_pool_mib=(0 if lazy_d2d else int(plan["super_pool_mib"])),
                fine_kv_pool_mib=int(plan["fine_kv_pool_mib"]),
                super_handle_mib=int(self.policy.super_handle_mib),
                transient_va_gib=int(self.policy.transient_va_gib),
                kv_va_gib=int(self.policy.kv_va_gib),
                allow_overflow=bool(plan["allow_overflow"]),
            )
            budget.attach_runtime_handles(
                vmm=self.vmm,
                pager=self.pager,
                secondary_pager=self.vlm_pager,
                quota_constrained=self._quota_constrained,
                memory_plan=self._memory_plan,
                vmm_initial_pool_mib=self._vmm_initial_pool_mib,
            )
            if callable(getattr(self.vmm, "set_allocator_controller", None)):
                self.vmm.set_allocator_controller(budget.allocator)
            if hasattr(self.vmm, "set_scoped_torch_hooks"):
                pt_frac = float(plan["pytorch_memory_fraction"]) if plan.get("pytorch_memory_fraction") is not None else None
                self.vmm.set_scoped_torch_hooks(pt_quota_fraction=pt_frac, pre_scope_hwm_cb=self._update_hwm)
            if self.pager is not None:
                use_elastic_split = bool(
                    self._quota_constrained and self.vlm_pager is not None
                    and int(self.policy.num_gpus) >= 2 and str(self.policy.routing_mode) == "dual_path"
                )
                if not self._quota_constrained:
                    init_alpha = 1.0
                elif use_elastic_split:
                    init_alpha = 1.0 if (self.rank % 2 == 1) else 0.0
                else:
                    init_alpha = 0.0 if self.vlm_pager is not None else float(self.policy.initial_alphas.get(self.rank, 1.0))
                if self._quota_constrained and not bool(plan["allow_overflow"]):
                    max_fit = int(plan["super_pool_mib"]) // max(1, self.pager.layer_stride_mib)
                    init_alpha = min(init_alpha, min(1.0, float(max_fit) / float(max(1, self.pager.num_layers))))
                self._initial_bound_alpha = float(init_alpha)
                self.pager.bind_vmm(self.vmm, initial_alpha=init_alpha)
                if lazy_d2d and callable(getattr(self.vmm, "reset_suite_stats", None)):
                    self.vmm.reset_suite_stats()
            if self.vlm_pager is not None:
                vlm_fit = self.vlm_pager.layers_fitting_bytes(int(plan["super_pool_mib"]) * MIB)
                vlm_init = 0.0 if float(getattr(self, "_initial_bound_alpha", 0.0)) > 0.0 else min(1.0, float(vlm_fit) / float(max(1, self.vlm_pager.num_layers)))
                self._initial_vlm_alpha = float(vlm_init)
                self.vlm_pager.bind_vmm(self.vmm, initial_alpha=vlm_init)
        else:
            self._quota_constrained = bool(
                (getattr(self.policy, "gpu_memory_quota_mib", None) or 0.0) > 0.0
                or (getattr(self.policy, "gpu_memory_fraction", None) is not None and float(self.policy.gpu_memory_fraction) < 0.999)
            )
            if is_cuda and self._quota_constrained and budget.allocator.baseline_pt_fraction is None:
                raw_frac = getattr(self.policy, "gpu_memory_fraction", None)
                raw_quota = getattr(self.policy, "gpu_memory_quota_mib", None)
                if raw_frac is not None and (raw_quota is None or float(raw_quota) <= 0.0):
                    budget.set_baseline_memory_fraction(float(raw_frac), apply_now=True)
                else:
                    budget.apply_load_quota_fraction()
            if self.vlm_naive_offloader is not None and not self.vlm_naive_offloader.is_resident:
                if self.naive_offloader is not None and self.naive_offloader.is_resident:
                    self.naive_offloader.drop_from_gpu(force=True)
                self.vlm_naive_offloader.swap_in_sync()

        if is_cuda:
            budget.release_torch_cache("internvlu_bind_runtime_resources_post")
            probe.reset_peak_memory_stats()
            pt_mib = float(probe.memory_reserved() / MIB)
            self._max_pytorch_reserved_mib = pt_mib
            self._max_reserved_mib = pt_mib + self._vmm_physical_pool_mib()
        self._update_hwm()
        return {
            "resident_alpha": self.resident_alpha(),
            "reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "combined_physical_mib": round(self._max_reserved_mib, 2),
            "pytorch_reserved_mib": round(self._max_pytorch_reserved_mib, 2),
            "vmm_physical_pool_mib": round(self._vmm_physical_pool_mib(), 2),
            "kv_free_bytes": self.available_kv_bytes(),
            "memory_plan": dict(self._memory_plan),
        }

    def warmup(self) -> None:
        self.reset_peak_memory_stats()

    def _load_pil_if_any(self, cmd: dict[str, Any]) -> Any:
        paths = cmd.get("image_paths") or []
        return self._load_pil_from_disk(str(paths[0]), allow_missing=True) if paths else None

    @contextmanager
    def _vlm_execution_scope(self):
        vlm_off = getattr(self, "vlm_naive_offloader", None)
        if vlm_off is not None:
            dit_off = getattr(self, "naive_offloader", None)
            if dit_off is not None and dit_off.is_resident:
                dit_off.drop_from_gpu(force=True)
            if not vlm_off.is_resident:
                if self._is_cuda_device():
                    gc.collect()
                    self._sync_budget().release_torch_cache("internvlu_vlm_naive_swap_in", record_hwm=False)
                vlm_off.swap_in_sync()
                self._update_hwm()
            yield
            return
        if self.vlm_pager is None or self.vmm is None:
            yield
            return
        if self.pager is not None and self.pager.expert_id >= 0:
            self.vmm.set_expert_pinned(self.pager.expert_id, False)
        cur_vlm = int(self.vmm.expert_resident_count(self.vlm_pager.expert_id))
        missing_vlm = max(0, int(self.vlm_pager.num_layers) - cur_vlm)
        if self.vlm_pager.spec.install_module_hooks and self.vlm_pager.spec.hook_modules and self.vlm_pager.num_layers > 1:
            if missing_vlm > 0:
                self._transient_expert_reloads += 1
                self._transient_expert_reload_layers += missing_vlm
            with self.vlm_pager.generation_mode(prefetch_all=True, pacer=self.pacer, rank=self.rank):
                self.vlm_pager.wait_layer_if_needed(0, "vlm_stage0_entry")
                yield
            return
        if missing_vlm > 0:
            pacer_cm = self.pacer.acquire_process_slot(self.rank) if self.pacer is not None else nullcontext()
            with pacer_cm:
                self.vmm.set_expert_pinned(self.vlm_pager.expert_id, True)
                try:
                    self.vlm_pager.ensure_all_resident_sync()
                    self._transient_expert_reloads += 1
                    self._transient_expert_reload_layers += missing_vlm
                except BaseException:
                    self.vmm.set_expert_pinned(self.vlm_pager.expert_id, False)
                    raise
        with self.vlm_pager.generation_mode(prefetch_all=True):
            yield

    def _run_vlm_text_generate(self, prompt_arg: str | list[str], image_arg: Any, max_new_tokens: int) -> tuple[Any, float, _TokenTimingStreamer]:
        import torch

        streamer = _TokenTimingStreamer()
        t0 = time.perf_counter()
        pipe_gen_fn = getattr(self.pipe, "_generate", None)
        vlm_gen_fn = getattr(getattr(self.pipe, "vlm", None), "generate", None)
        proc_fn = getattr(self.pipe, "processor", None)
        if callable(pipe_gen_fn) and callable(vlm_gen_fn) and callable(proc_fn):
            inputs = proc_fn(prompt=prompt_arg, image=image_arg, generation_mode="text", padding=True, return_tensors="pt")
            inputs = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
            return pipe_gen_fn(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False, streamer=streamer), t0, streamer

        call_kwargs: dict[str, Any] = {
            "prompt": prompt_arg,
            "image": image_arg,
            "generation_mode": "text",
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
        }
        try:
            sig = self._get_cached_call_params("pipe_call", self.pipe.__call__)
            if "streamer" in sig or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values()):
                call_kwargs["streamer"] = streamer
        except Exception:
            pass
        return self.pipe(**call_kwargs), t0, streamer

    def _finalize_ar_entry(
        self,
        entry: dict[str, Any],
        raw_prompt: str,
        tok_seq: list[int],
        stamps: list[float],
        t_ref_s: float,
        fallback_step_ms: float,
        *,
        q_wait_ms: float = 0.0,
        alpha_now: float,
        free_kv_now: int,
        batched_width: int | None = None,
    ) -> dict[str, Any]:
        n_tok = max(1, len(tok_seq))
        txt = self.pipe.tokenizer.decode(tok_seq, skip_special_tokens=True) if tok_seq else ""
        if stamps:
            used = stamps[:n_tok]
            ttft_ms = q_wait_ms + max(0.0, (used[0] - t_ref_s) * 1000.0)
            tpots_ms = [round(max(0.0, (used[k] - used[k - 1]) * 1000.0), 2) for k in range(1, len(used))]
        else:
            ttft_ms = q_wait_ms + fallback_step_ms
            tpots_ms = [round(fallback_step_ms, 2)] * max(0, n_tok - 1)
        hist = list(entry.get("history") or [])
        hist.append((raw_prompt, txt))
        entry["history"] = hist
        kv_b = max(int(entry.get("bridge_bytes", 4096)), _estimate_vlm_context_bytes(hist, raw_prompt, num_images=len(entry.get("images") or [])))
        entry["bridge_bytes"] = kv_b
        out: dict[str, Any] = {
            "text": txt,
            "tokens": n_tok,
            "ttft_ms": round(ttft_ms, 2),
            "tpots_ms": tpots_ms,
            "kv_bytes": kv_b,
            "resident_alpha": alpha_now,
            "kv_free_bytes": free_kv_now,
        }
        if batched_width is not None:
            out["batched_width"] = batched_width
        return out

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        import torch

        prompt = str(cmd["prompt"])
        prep_dit = bool(cmd.get("prepare_for_dit", False))
        prev_ent = self._ctx_store.get(ctx_id)
        if prev_ent is not None:
            history: list[tuple[str, str]] = list(prev_ent.get("history") or [])
        elif cmd.get("vlm_history"):
            history = [(str(p[0]), str(p[1])) for p in cmd["vlm_history"] if isinstance(p, (list, tuple)) and len(p) >= 2]
        else:
            history = []
        images: list[Any] = list(prev_ent.get("images") or []) if prev_ent is not None else []

        use_prev = cmd.get("use_prev_image")
        pil_img = None
        if use_prev:
            if cmd.get("prev_image_path"):
                pil_img = self._load_pil_from_disk(str(cmd["prev_image_path"]), allow_missing=True)
            if pil_img is None and prev_ent is not None:
                pil_img = prev_ent.get("pil_img")
        if pil_img is None:
            pil_img = self._load_pil_if_any(cmd)
        if pil_img is None and use_prev is None and prev_ent is not None and not cmd.get("image_paths"):
            pil_img = prev_ent.get("pil_img")
        if pil_img is not None and (not images or images[-1] is not pil_img):
            images = (images + [pil_img])[-4:]

        if not prep_dit:
            est_b = _estimate_vlm_context_bytes(history, prompt, num_images=len(images))
            self._ctx_store[ctx_id] = {"prompt": prompt, "pil_img": pil_img, "images": images, "history": history, "bridge_bytes": est_b}
            return est_b

        self._maybe_empty_cache(min_unused_mib=256)
        stride = self.pipe.processor.image_gen_processor.merge_size * self.pipe.processor.image_gen_processor.patch_size
        gh = (int(cmd.get("height", 512)) // stride) * stride
        gw = (int(cmd.get("width", 512)) // stride) * stride
        with torch.inference_mode():
            with self._vlm_execution_scope():
                inp = self.pipe.processor(prompt=prompt, image=pil_img, generation_mode="image", padding=True, return_tensors="pt", height=gh, width=gw)
                inp = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inp.items()}
                v_out = self.pipe.vlm.generate_hidden_states(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], pixel_values=inp.get("pixel_values"))
            diff_inp = self.pipe._prepare_diffusion_inputs(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                pixel_values=inp.get("pixel_values"),
                pixel_values_gen=inp.get("pixel_values_gen"),
                image_grid_thw_gen=inp.get("image_grid_thw_gen"),
                generation_flags=inp["generation_flags"],
                vlm_hidden_states=v_out.hidden_states,
            )
            del inp, v_out
        if self._is_cuda_device():
            torch.cuda.current_stream(self.device).synchronize()
        self._update_hwm()
        self._maybe_empty_cache(min_unused_mib=256)
        b_bytes = _bridge_tensor_nbytes(diff_inp)
        self._ctx_store[ctx_id] = {
            "prompt": prompt, "pil_img": pil_img, "images": images, "history": history,
            "diff_inp": diff_inp, "gh": gh, "gw": gw, "bridge_bytes": b_bytes,
        }
        return b_bytes

    def decode_ar(self, ctx_id: str, max_tokens: int) -> dict[str, Any]:
        import torch

        entry = self._ctx_store[ctx_id]
        prompt = str(entry["prompt"])
        eff_prompt = _format_prompt_with_history(prompt, list(entry.get("history") or []))
        self._maybe_empty_cache(min_unused_mib=256)
        with self._vlm_execution_scope(), torch.inference_mode():
            out, t0, streamer = self._run_vlm_text_generate(eff_prompt, entry.get("pil_img"), int(max_tokens))
        if self._is_cuda_device():
            torch.cuda.current_stream(self.device).synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._update_hwm()
        self._maybe_empty_cache(min_unused_mib=256)
        tok_seq = _trim_internvlu_generated_tokens(out.generate_output[0], self.pipe.tokenizer)
        return self._finalize_ar_entry(
            entry, prompt, tok_seq, streamer.step_timestamps_s, t0, dt_ms / float(max(1, len(tok_seq))),
            alpha_now=self.resident_alpha(), free_kv_now=self.available_kv_bytes(),
        )

    def _snapshot_ctx_entry(self, cid: str) -> tuple[bool, dict[str, Any] | None]:
        ent = self._ctx_store.get(cid)
        if ent is None:
            return False, None
        snap = dict(ent)
        if "history" in snap and snap["history"] is not None:
            snap["history"] = list(snap["history"])
        if "images" in snap and snap["images"] is not None:
            snap["images"] = list(snap["images"])
        return True, snap

    def _restore_ctx_snapshots(self, snaps: dict[str, tuple[bool, dict[str, Any] | None]]) -> None:
        for cid, (existed, snap) in snaps.items():
            if not existed:
                self._ctx_store.pop(cid, None)
            elif snap is not None:
                self._ctx_store[cid] = snap

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import torch

        if not batch_cmds:
            return []
        pre_snaps: dict[str, tuple[bool, dict[str, Any] | None]] = {}
        for cmd in batch_cmds:
            cid = str(cmd["ctx_id"])
            if cid not in pre_snaps:
                pre_snaps[cid] = self._snapshot_ctx_entry(cid)
        try:
            if any(bool(c.get("prepare_for_dit")) for c in batch_cmds):
                results: list[dict[str, Any]] = []
                for cmd in batch_cmds:
                    cid = str(cmd["ctx_id"])
                    enq_s, t_cmd0 = self.normalized_enqueue_time_s(cmd), time.perf_counter()
                    if not cmd.get("_skip_prepare", False):
                        self.prepare_turn(cid, dict(cmd, prepare_for_dit=False))
                    ar_out = self.decode_ar(cid, max(1, int(cmd.get("max_ar_tokens", 32))))
                    if bool(cmd.get("prepare_for_dit")):
                        base_p = str(cmd.get("prompt", self._ctx_store[cid].get("prompt", "")))
                        cot_p = f"{base_p}\n{ar_out['text']}".strip() if ar_out.get("text") else base_p
                        ar_out["kv_bytes"] = self.prepare_turn(cid, dict(cmd, prompt=cot_p, prepare_for_dit=True))
                        ar_out["kv_free_bytes"], ar_out["resident_alpha"] = self.available_kv_bytes(), self.resident_alpha()
                    if enq_s > 0.0:
                        ar_out["ttft_ms"] = round(float(ar_out["ttft_ms"]) + max(0.0, (t_cmd0 - enq_s) * 1000.0), 2)
                    results.append(ar_out)
                return results

            if len(batch_cmds) <= 1 or any(self._is_multimodal_ar_cmd(c) for c in batch_cmds):
                return super().decode_ar_batch(batch_cmds)

            t_start = time.perf_counter()
            raw_prompts, prompts, max_toks = [], [], []
            for cmd in batch_cmds:
                cid = str(cmd["ctx_id"])
                if not cmd.get("_skip_prepare", False):
                    self.prepare_turn(cid, cmd)
                ent = self._ctx_store[cid]
                raw_p = str(ent["prompt"])
                raw_prompts.append(raw_p)
                prompts.append(_format_prompt_with_history(raw_p, list(ent.get("history") or [])))
                max_toks.append(max(1, int(cmd.get("max_ar_tokens", 32))))

            self._maybe_empty_cache(min_unused_mib=256)
            with self._vlm_execution_scope(), torch.inference_mode():
                out, t_gen0, streamer = self._run_vlm_text_generate(prompts, None, max(max_toks))
            if self._is_cuda_device():
                torch.cuda.current_stream(self.device).synchronize()
            dt_ms = (time.perf_counter() - t_gen0) * 1000.0
            self._update_hwm()
            self._maybe_empty_cache(min_unused_mib=256)

            alpha_now, free_kv_now = self.resident_alpha(), self.available_kv_bytes()
            trimmed = [_trim_internvlu_generated_tokens(out.generate_output[i][: max_toks[i]], self.pipe.tokenizer) for i in range(len(batch_cmds))]
            per_step_ms = dt_ms / float(max((max(1, len(s)) for s in trimmed), default=1))
            results = []
            for idx, cmd in enumerate(batch_cmds):
                enq_s = self.normalized_enqueue_time_s(cmd)
                q_wait_ms = max(0.0, (t_start - enq_s) * 1000.0) if enq_s > 0.0 else 0.0
                results.append(
                    self._finalize_ar_entry(
                        self._ctx_store[str(cmd["ctx_id"])], raw_prompts[idx], trimmed[idx],
                        streamer.step_timestamps_s, t_start, per_step_ms,
                        q_wait_ms=q_wait_ms, alpha_now=alpha_now, free_kv_now=free_kv_now, batched_width=len(batch_cmds),
                    )
                )
            return results
        except BaseException:
            self._restore_ctx_snapshots(pre_snaps)
            raise

    def pack_state(self, ctx_id: str, include_cfg_dup: bool = False) -> PackedTransferState:
        import torch

        entry = self._ctx_store[ctx_id]
        if entry.get("packed_flat") is not None:
            meta = dict(entry["packed_meta"], gh=int(entry.get("gh", 0)), gw=int(entry.get("gw", 0)), has_diff_inp=bool(entry.get("has_diff_inp", True)))
            flat = entry.pop("packed_flat")
        elif "diff_inp" in entry and entry["diff_inp"] is not None:
            raw_meta, flat = pack_internvlu_bridge_state(entry["diff_inp"], device=self.device)
            meta = dict(raw_meta, gh=int(entry.get("gh", 0)), gw=int(entry.get("gw", 0)), has_diff_inp=True)
        else:
            flat = torch.empty((0,), dtype=torch.uint8, device=self.device)
            meta = {"total_bytes": 0, "tree": {}, "gh": int(entry.get("gh", 0)), "gw": int(entry.get("gw", 0)), "has_diff_inp": False}
        total_b = int(meta["total_bytes"])
        logical_b = total_b if meta.get("has_diff_inp", True) else max(total_b, int(entry.get("bridge_bytes", 0)))
        meta.update({"logical_bytes": logical_b, "prompt": str(entry.get("prompt", "")), "history": [[str(q), str(a)] for q, a in (entry.get("history") or [])]})
        return PackedTransferState(meta=meta, payload=flat, logical_bytes=logical_b)

    def unpack_state(self, new_ctx_id: str, meta: dict[str, Any], raw_payload: Any) -> int:
        has_diff_inp = bool(meta.get("has_diff_inp", bool(meta.get("tree")) or ("gh" in meta and "gw" in meta)))
        total_b = int(meta.get("total_bytes", 0))
        logical_b = total_b if has_diff_inp else int(meta.get("logical_bytes", total_b))
        entry: dict[str, Any] = {
            "prompt": str(meta.get("prompt", "")),
            "history": [(str(p[0]), str(p[1])) for p in (meta.get("history") or []) if isinstance(p, (list, tuple)) and len(p) >= 2],
            "images": [],
            "bridge_bytes": logical_b,
        }
        if has_diff_inp:
            entry["diff_inp"] = unpack_internvlu_bridge_state(meta, raw_payload)
            entry["gh"] = int(meta["gh"])
            entry["gw"] = int(meta["gw"])
        self._ctx_store[new_ctx_id] = entry
        self._update_hwm()
        return logical_b

    def _is_multimodal_ar_cmd(self, cmd: dict[str, Any]) -> bool:
        if bool(cmd.get("prepare_for_dit")) or bool(cmd.get("image_paths")) or bool(cmd.get("use_prev_image")):
            return True
        if cmd.get("use_prev_image") is None:
            ent = self._ctx_store.get(str(cmd["ctx_id"]))
            return bool(ent is not None and ent.get("pil_img") is not None)
        return False

    def _partition_preempt_waves(self, ar_cmds: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        if len(ar_cmds) <= 1:
            return [ar_cmds] if ar_cmds else []
        now_s = time.perf_counter()
        has_slo = any("_slo_intact" in c for c in ar_cmds)

        def _sort_key(c: dict[str, Any]) -> tuple[int, int, float, float]:
            serial = 1 if self._is_multimodal_ar_cmd(c) else 0
            recv_s = self.normalized_enqueue_time_s(c, default_s=now_s)
            if not has_slo:
                return (0, serial, 0.0, recv_s)
            slack_ms = float(c.get("_slo_budget_ms", 1e9)) - max(0.0, (now_s - recv_s) * 1000.0)
            feas = slack_ms >= 0.0
            bucket = 0 if (feas and bool(c.get("_slo_intact", True))) else (1 if feas else 2)
            return (bucket, serial, slack_ms if feas else -slack_ms, recv_s)

        max_b = max(1, int(getattr(self.policy, "max_ar_batch_size", 8)))
        waves: list[list[dict[str, Any]]] = []
        text_buf: list[dict[str, Any]] = []
        for cmd in sorted(ar_cmds, key=_sort_key):
            if self._is_multimodal_ar_cmd(cmd):
                if text_buf:
                    waves.append(text_buf)
                    text_buf = []
                waves.append([cmd])
            else:
                text_buf.append(cmd)
                if len(text_buf) >= max_b:
                    waves.append(text_buf)
                    text_buf = []
        if text_buf:
            waves.append(text_buf)
        return waves

    def _serve_preempted_wave(self, wave_cmds: list[dict[str, Any]], emit_preempt_ack: Callable[[dict[str, Any]], None]) -> int:
        if not wave_cmds:
            return 0
        try:
            t_w0 = time.perf_counter()
            batch_outs = self.decode_ar_batch(wave_cmds)
            per_cmd_ms = max(0.0, (time.perf_counter() - t_w0) * 1000.0) / float(max(1, len(wave_cmds)))
            alpha_now, kv_free_now = self.resident_alpha(), self.available_kv_bytes()
            for cmd, ar_res in zip(wave_cmds, batch_outs):
                emit_preempt_ack({
                    "cmd_id": cmd.get("cmd_id"), "rank": self.rank, "status": "ok", "ctx_id": str(cmd["ctx_id"]),
                    **ar_res, "resident_alpha": alpha_now, "kv_free_bytes": kv_free_now, "preempted_mid_dit": True,
                    "ar_compute_ms": round(per_cmd_ms, 2),
                })
            return len(wave_cmds)
        except BaseException as exc:
            if len(wave_cmds) > 1:
                return sum(self._serve_preempted_wave([single], emit_preempt_ack) for single in wave_cmds)
            if is_oom_exception(exc):
                gc.collect()
            self._emit_preempt_error_ack(emit_preempt_ack, wave_cmds[0].get("cmd_id"), exc, include_telemetry_on_oom=True)
            return 0

    def _serve_preempted_ar_cmds(self, ar_cmds: list[dict[str, Any]], emit_preempt_ack: Callable[[dict[str, Any]], None]) -> int:
        return sum(self._serve_preempted_wave(w, emit_preempt_ack) for w in self._partition_preempt_waves(ar_cmds)) if ar_cmds else 0

    @contextmanager
    def _dit_preempt_hooks(
        self,
        *,
        gh: int,
        gw: int,
        steps: int,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None,
    ):
        """Context manager installing M4 layer-chunk / step-boundary preemption hooks on InternVL-U DiT."""
        import torch

        state = {"yield_count": 0, "preempt_yield_ms": 0.0}
        sched_obj = getattr(self.pipe.image_pipeline, "scheduler", None)
        orig_sched_step = getattr(sched_obj, "step", None)
        preempt_mode = str(getattr(self.policy, "preemption_mode", "non_preemptive"))
        if (
            preempt_mode == "non_preemptive"
            or self.vlm_naive_offloader is not None
            or poll_preempt_cmds is None
            or emit_preempt_ack is None
            or not callable(orig_sched_step)
        ):
            yield state
            return

        is_cuda = self._is_cuda_device()
        need_vmm_handoff = bool(self._quota_constrained and self.pager is not None and self.vlm_pager is not None and self.vmm is not None)
        est_wave_ms = 2400.0 if need_vmm_handoff else 1600.0
        dit_budget = DitSloBudgetTracker.from_dit_cmd(
            cmd,
            guard_enabled=bool(getattr(self.policy, "enable_dit_slo_preempt_guard", False)),
            hw_key=(gh, gw),
            est_wave_ms=est_wave_ms,
            generous_aged_slack_ms=est_wave_ms + 2400.0,
        )
        dit_slo_intact = dit_budget.dit_slo_intact
        step_counter = 0
        last_vmm_yield_t = 0.0
        pace_pending_ev: Any = None
        layer_hook_handles: list[Any] = []

        def _serve_bounded(polled: list[dict[str, Any]]) -> int:
            if not polled:
                return 0
            if not dit_slo_intact:
                t0 = time.perf_counter()
                n = self._serve_preempted_ar_cmds(polled, emit_preempt_ack)
                state["preempt_yield_ms"] += (time.perf_counter() - t0) * 1000.0
                return n
            now_s, served_tot = time.perf_counter(), 0
            for wave in self._partition_preempt_waves(polled):
                if not dit_budget.can_preempt_wave(preempt_yield_ms=state["preempt_yield_ms"]):
                    break
                if not dit_budget.wave_eligible(
                    wave,
                    now_s=now_s,
                    preempt_yield_ms=state["preempt_yield_ms"],
                    enqueue_time_fn=self.normalized_enqueue_time_s,
                ):
                    continue
                t0 = time.perf_counter()
                served_tot += self._serve_preempted_wave(wave, emit_preempt_ack)
                state["preempt_yield_ms"] += (time.perf_counter() - t0) * 1000.0
            return served_tot

        dec_mod = getattr(self.pipe, "generation_decoder", None)
        dec_inner = getattr(dec_mod, "decoder", dec_mod) if dec_mod is not None else None
        raw_blocks = (getattr(dec_inner, "transformer_blocks", None) or getattr(dec_inner, "blocks", None)) if dec_inner is not None else None
        hook_blocks = list(raw_blocks) if (raw_blocks is not None and len(raw_blocks) >= 2 and all(hasattr(b, "register_forward_hook") for b in raw_blocks)) else []
        use_layer_chunk = bool((not need_vmm_handoff) and preempt_mode == "layer_chunk" and len(hook_blocks) >= 2 and max(gh, gw) >= 1024)

        if use_layer_chunk:
            pace_chunk = min(4, max(2, len(hook_blocks) // 2))

            def _block_hook(_m: Any, _i: Any, _o: Any) -> None:
                nonlocal pace_pending_ev
                if not dit_budget.can_preempt_wave(preempt_yield_ms=state["preempt_yield_ms"]):
                    return
                if is_cuda:
                    ev = torch.cuda.current_stream(self.device).record_event()
                    if pace_pending_ev is not None:
                        pace_pending_ev.synchronize()
                    pace_pending_ev = ev
                polled_mid = poll_preempt_cmds()
                if polled_mid:
                    if is_cuda:
                        torch.cuda.current_stream(self.device).synchronize()
                    pace_pending_ev = None
                    if _serve_bounded(polled_mid) > 0:
                        state["yield_count"] += 1

            for b_idx in range(pace_chunk - 1, len(hook_blocks) - 1, pace_chunk):
                layer_hook_handles.append(hook_blocks[b_idx].register_forward_hook(_block_hook))

        def _step_with_preempt(*s_args: Any, **s_kwargs: Any) -> Any:
            nonlocal step_counter, last_vmm_yield_t, pace_pending_ev
            step_out = orig_sched_step(*s_args, **s_kwargs)
            step_counter += 1
            if use_layer_chunk and is_cuda and pace_pending_ev is not None:
                pace_pending_ev.synchronize()
                pace_pending_ev = None
            if (steps >= 2 and step_counter >= steps) or not dit_budget.can_preempt_wave(preempt_yield_ms=state["preempt_yield_ms"]):
                pace_pending_ev = None
                return step_out
            if (not use_layer_chunk) and is_cuda:
                ev = torch.cuda.current_stream(self.device).record_event()
                if pace_pending_ev is not None:
                    pace_pending_ev.synchronize()
                pace_pending_ev = ev
            if need_vmm_handoff and last_vmm_yield_t > 0.0 and (time.perf_counter() - last_vmm_yield_t) < 2.0:
                return step_out
            polled = poll_preempt_cmds()
            if not polled:
                return step_out
            if dit_slo_intact and not dit_budget.wave_eligible(
                polled,
                now_s=time.perf_counter(),
                preempt_yield_ms=state["preempt_yield_ms"],
                enqueue_time_fn=self.normalized_enqueue_time_s,
            ):
                return step_out
            pace_pending_ev = None
            t_ar0 = time.perf_counter()
            if need_vmm_handoff:
                assert self.vmm is not None and self.pager is not None and self.vlm_pager is not None
                if callable(getattr(self.vmm, "sync_expert_h2d", None)):
                    self.vmm.sync_expert_h2d(self.pager.expert_id)
                self.pager.suspend_generation_for_preemption(unpin_expert=False)
                if is_cuda:
                    torch.cuda.current_stream(self.device).synchronize()
                self.vmm.set_expert_pinned(self.pager.expert_id, False)
                self._maybe_empty_cache(min_unused_mib=128)
            elif self._quota_constrained:
                self._maybe_empty_cache(min_unused_mib=128)
            served_n = 0
            try:
                if dit_slo_intact:
                    state["preempt_yield_ms"] += (time.perf_counter() - t_ar0) * 1000.0
                    served_n = _serve_bounded(polled)
                    t_ar0 = time.perf_counter()
                else:
                    served_n = self._serve_preempted_ar_cmds(polled, emit_preempt_ack)
            finally:
                if need_vmm_handoff:
                    assert self.vmm is not None and self.pager is not None and self.vlm_pager is not None
                    if self.vlm_pager.expert_id >= 0:
                        self.vmm.set_expert_pinned(self.vlm_pager.expert_id, False)
                    self._maybe_empty_cache(min_unused_mib=128)
                    resumed_layers = int(self.pager.resume_generation_prefetch_async(pacer=self.pacer, rank=self.rank) or 0)
                    if resumed_layers > 0:
                        self._transient_expert_reloads += 1
                        self._transient_expert_reload_layers += resumed_layers
                    last_vmm_yield_t = time.perf_counter()
            state["preempt_yield_ms"] += (time.perf_counter() - t_ar0) * 1000.0
            if served_n > 0:
                state["yield_count"] += 1
            return step_out

        sched_obj.step = _step_with_preempt
        try:
            yield state
        finally:
            for h_blk in layer_hook_handles:
                try:
                    h_blk.remove()
                except Exception:
                    pass
            if sched_obj is not None:
                sched_obj.step = orig_sched_step

    def generate_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        from PIL import Image
        import torch

        entry = self._ctx_store[ctx_id]
        stride = self.pipe.processor.image_gen_processor.merge_size * self.pipe.processor.image_gen_processor.patch_size
        req_gh = (int(cmd.get("height", entry.get("gh", 512))) // stride) * stride
        req_gw = (int(cmd.get("width", entry.get("gw", 512))) // stride) * stride
        reject_reason = self._check_graceful_admission_dit(req_gh, req_gw)
        if reject_reason is not None:
            return {
                "status": "rejected",
                "ctx_id": ctx_id,
                "error": reject_reason,
                "resident_alpha": self.resident_alpha(),
                "kv_free_bytes": self.available_kv_bytes(),
            }
        if "diff_inp" not in entry or ((req_gh, req_gw) != (int(entry["gh"]), int(entry["gw"])) and getattr(self.pipe, "vlm", None) is not None):
            self.prepare_turn(ctx_id, dict(cmd, prompt=str(entry.get("prompt") or cmd.get("prompt", "")), height=req_gh, width=req_gw, prepare_for_dit=True))
            entry = self._ctx_store[ctx_id]

        diff_inp = entry["diff_inp"]
        entry.pop("packed_flat", None)
        gh, gw = int(entry["gh"]), int(entry["gw"])
        steps, seed = int(cmd.get("dit_steps", 16)), int(cmd.get("seed", 42))
        is_cuda = self._is_cuda_device()
        self._maybe_empty_cache(min_unused_mib=256)

        vmm_st0 = self.vmm.stats_dict() if (self.pager is not None and self.vmm is not None) else None
        h2d_weight_ms, vae_ms, t0 = 0.0, 0.0, time.perf_counter()
        vlm_offloaded_for_dit = False
        vlm_reloaded_bytes = 0
        dec_swapped_in = False

        use_regime_a_fast = (
            (not self._quota_constrained) and self.pager is not None and self.vmm is not None
            and self.vmm.expert_resident_count(self.pager.expert_id) == self.pager.num_layers
        )
        img_pipe_params = self._get_cached_call_params("image_pipeline_call", self.pipe.image_pipeline.__call__)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        base_kwargs: dict[str, Any] = {
            **diff_inp, "all_cfg_scale": 4.5, "part_cfg_scale": 2.0, "num_inference_steps": steps,
            "num_images_per_prompt": 1, "use_resolution_binning": False, "height": gh, "width": gw, "generator": gen,
        }
        stream_synced = False

        try:
            if self.vlm_naive_offloader is not None and self.vlm_naive_offloader.is_resident:
                t_vlm_off0 = time.perf_counter()
                self.vlm_naive_offloader.drop_from_gpu(force=True)
                if is_cuda:
                    self._sync_budget().release_torch_cache("internvlu_dit_vlm_offload", record_hwm=False)
                h2d_weight_ms += (time.perf_counter() - t_vlm_off0) * 1000.0
                vlm_offloaded_for_dit = True
            if self.naive_offloader is not None:
                t_sw0 = time.perf_counter()
                if self.naive_offloader.swap_in_sync():
                    h2d_weight_ms += (time.perf_counter() - t_sw0) * 1000.0
                    dec_swapped_in = True
            with self._dit_preempt_hooks(
                gh=gh, gw=gw, steps=steps, cmd=cmd, poll_preempt_cmds=poll_preempt_cmds, emit_preempt_ack=emit_preempt_ack
            ) as p_state:
                if self.vlm_pager is not None and self.vmm is not None and self.vlm_pager.expert_id >= 0:
                    self.vmm.set_expert_pinned(self.vlm_pager.expert_id, False)
                with torch.inference_mode():
                    if self.pager is not None and self.vmm is not None and not use_regime_a_fast:
                        with self.pager.generation_mode(prefetch_all=True, pacer=self.pacer, rank=self.rank):
                            self.pager.wait_layer_if_needed(0, "prepare_forward_input")
                            latents_out = self.pipe.image_pipeline(**base_kwargs, output_type="latent").images
                        lat_bf16 = latents_out.to(torch.bfloat16)
                        del latents_out
                        self._maybe_empty_cache(min_unused_mib=128)
                        t_vae0 = time.perf_counter()
                        imgs_t = self.pipe.image_pipeline.latents_to_pixels(lat_bf16)
                        if is_cuda:
                            torch.cuda.current_stream(self.device).synchronize()
                            stream_synced = True
                        vae_ms = (time.perf_counter() - t_vae0) * 1000.0
                        del lat_bf16
                    elif (
                        self._quota_constrained
                        and self.naive_offloader is not None
                        and callable(getattr(self.pipe.image_pipeline, "latents_to_pixels", None))
                        and (
                            "output_type" in img_pipe_params
                            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in img_pipe_params.values())
                        )
                    ):
                        if "generator_device" in img_pipe_params:
                            base_kwargs["generator_device"] = None
                        latents_out = self.pipe.image_pipeline(**base_kwargs, output_type="latent").images
                        lat_bf16 = latents_out.to(torch.bfloat16)
                        del latents_out
                        if is_cuda:
                            torch.cuda.current_stream(self.device).synchronize()
                        self._update_hwm()
                        self.naive_offloader.drop_from_gpu(force=True)
                        if is_cuda:
                            self._sync_budget().release_torch_cache("internvlu_dit_naive_pre_vae", record_hwm=False)
                        t_vae0 = time.perf_counter()
                        imgs_t = self.pipe.image_pipeline.latents_to_pixels(lat_bf16)
                        if is_cuda:
                            torch.cuda.current_stream(self.device).synchronize()
                            stream_synced = True
                        vae_ms = (time.perf_counter() - t_vae0) * 1000.0
                        del lat_bf16
                    else:
                        if "generator_device" in img_pipe_params:
                            base_kwargs["generator_device"] = None
                        imgs_t = self.pipe.image_pipeline(**base_kwargs).images
        finally:
            if is_cuda and not stream_synced:
                try:
                    torch.cuda.current_stream(self.device).synchronize()
                except Exception:
                    pass
            self._update_hwm()
            if self.naive_offloader is not None:
                self.naive_offloader.drop_from_gpu(force=True)
            if vlm_offloaded_for_dit and self.vlm_naive_offloader is not None:
                if is_cuda:
                    self._sync_budget().release_torch_cache("internvlu_dit_vlm_reload", record_hwm=False)
                t_vlm_rel0 = time.perf_counter()
                try:
                    if self.vlm_naive_offloader.swap_in_sync():
                        h2d_weight_ms += (time.perf_counter() - t_vlm_rel0) * 1000.0
                        vlm_reloaded_bytes = int(getattr(self.vlm_naive_offloader, "total_bytes", 0))
                except Exception:
                    self.vlm_naive_offloader.drop_from_gpu(force=True)
                self._update_hwm()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        d_ms, loaded_layers, h2d_weight_bytes = self._vmm_h2d_delta(vmm_st0)
        h2d_weight_ms += d_ms
        turn_transient_reloads = 0
        if vmm_st0 is not None and loaded_layers > 0:
            self._transient_expert_reloads += 1
            self._transient_expert_reload_layers += int(loaded_layers)
            turn_transient_reloads += 1
        if vmm_st0 is None and self.naive_offloader is not None and h2d_weight_ms > 0.0:
            dec_b = int(getattr(self.naive_offloader, "total_bytes", 0)) if dec_swapped_in else 0
            loaded_layers, h2d_weight_bytes = int(self.num_expert_layers), dec_b + vlm_reloaded_bytes

        release_after_dit, save_tmp_path = bool(cmd.get("release_after_dit", False)), cmd.get("save_tmp_image_path")
        if (not release_after_dit) or save_tmp_path:
            img0 = imgs_t[0]
            if isinstance(img0, Image.Image):
                pil_img = img0.convert("RGB")
            else:
                # Cast to uint8 on GPU before `.cpu()` D2H to avoid 4x float32 PCIe transfer overhead.
                u8_hwc = (127.5 * img0.float() + 128.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
                pil_img = Image.fromarray(u8_hwc)
            if not release_after_dit:
                entry["pil_img"] = pil_img
                entry["images"] = (list(entry.get("images") or []) + [pil_img])[-4:]
            self._save_pil_if_requested(pil_img, save_tmp_path)
        del imgs_t

        queued_restore = 0
        if self.pager is not None and self.vmm is not None and self.policy.use_scoped_vae:
            restore_fn = getattr(self.pager, "restore_free_super_layers_async", None)
            if callable(restore_fn):
                queued_restore = int(restore_fn())
                if queued_restore > 0:
                    self._transient_expert_reloads += 1
                    self._transient_expert_reload_layers += int(queued_restore)
                    turn_transient_reloads += 1
        self._update_hwm()
        self._maybe_empty_cache(min_unused_mib=256)
        eff_alpha = self.resident_alpha()
        if queued_restore > 0 and self.pager is not None and self.pager.num_layers > 0:
            eff_alpha = min(1.0, eff_alpha + float(queued_restore) / float(self.pager.num_layers))

        return {
            "status": "ok",
            "ctx_id": ctx_id,
            "elapsed_ms": round(elapsed_ms, 2),
            "h2d_weight_ms": round(h2d_weight_ms, 2),
            "loaded_layers": int(loaded_layers),
            "h2d_weight_bytes": int(h2d_weight_bytes),
            "vae_ms": round(vae_ms, 2),
            "preempt_yield_ms": round(float(p_state["preempt_yield_ms"]), 2),
            "kv_bytes": int(entry.get("bridge_bytes", 0)),
            "resident_alpha": eff_alpha,
            "kv_free_bytes": self.available_kv_bytes(),
            "yield_count": int(p_state["yield_count"]),
            "transient_expert_reloads": int(turn_transient_reloads),
        }

    def reset_for_new_suite(self) -> float:
        for cid in [k for k in list(self._ctx_store.keys()) if not k.startswith("__warm_")]:
            self.release_context(cid)
        self._prepare_vmm_for_suite_reset((self.pager, self.vlm_pager))
        if self.vmm is not None and self.vlm_pager is not None:
            init_dec = float(getattr(self, "_initial_bound_alpha", 0.0))
            init_vlm = float(getattr(self, "_initial_vlm_alpha", 1.0))
            if self.pager is not None and init_dec <= 0.0:
                self.pager.set_residency_alpha(0.0)
            if init_vlm <= 0.0:
                self.vlm_pager.set_residency_alpha(0.0)
            if self.pager is not None and init_dec > 0.0:
                self.pager.set_residency_alpha(init_dec)
            if init_vlm > 0.0:
                self.vlm_pager.set_residency_alpha(init_vlm)
            self._finish_suite_reset_coalesce()
            return self.resident_alpha()
        if self.naive_offloader is not None and self.naive_offloader.is_resident:
            self.naive_offloader.drop_from_gpu(force=True)
        if self.vlm_naive_offloader is not None and not self.vlm_naive_offloader.is_resident:
            if self._is_cuda_device():
                gc.collect()
                self._sync_budget().release_torch_cache("internvlu_reset_suite_vlm_reload", record_hwm=False)
            self.vlm_naive_offloader.swap_in_sync()
        alpha_now = super().reset_for_new_suite()
        self._finish_suite_reset_coalesce()
        return alpha_now

    def release_context(self, ctx_id: str) -> None:
        self._ctx_store.pop(ctx_id, None)
        if self.vmm is None and self._is_cuda_device():
            self._sync_budget().release_torch_cache("internvlu_release_context_non_vmm")
        elif self._quota_constrained:
            self._maybe_empty_cache(min_unused_mib=256)

    def reset_peak_memory_stats(self) -> None:
        self._transient_expert_reloads = 0
        self._transient_expert_reload_layers = 0
        super().reset_peak_memory_stats()

    def memory_and_vmm_stats(self) -> dict[str, Any]:
        stats = super().memory_and_vmm_stats()
        vmm_st = stats.get("vmm_stats") or {}
        stats["memory_plan"] = dict(self._memory_plan)
        stats["transient_expert_reloads"] = int(self._transient_expert_reloads)
        stats["vmm_expert_reloads_after_eviction"] = int(self._transient_expert_reloads)
        stats["vmm_expert_reload_layers"] = max(
            int(self._transient_expert_reload_layers),
            int(vmm_st.get("expert_prefetch_layers_completed", 0)),
        )
        stats["vmm_expert_h2d_bytes"] = int(vmm_st.get("expert_h2d_bytes_total", 0))
        return stats

    def close(self) -> None:
        vlm_pgr, self.vlm_pager = self.vlm_pager, None
        vlm_off, self.vlm_naive_offloader = self.vlm_naive_offloader, None
        self._close_gpu_resources((vlm_pgr, vlm_off))


class InternVLUAdapter:
    """Narrow `ModelBackendAdapter` for `InternVL-U` (`bridge_mllm_dit`) plugged into `UnifiedModelRuntime`."""

    def __init__(
        self,
        rank: int,
        policy: Any,
        model_dir: Path | str | None = None,
        bench_root: Path | str | None = None,
        numa_node: int = 0,
        *,
        pipeline: Any | None = None,
        device: Any | None = None,
        device_index: int | None = None,
        cuda_probe: GpuDeviceProbe | None = None,
    ) -> None:
        self._inner = InternVLUCPTGAdapter(
            rank=rank,
            policy=policy,
            model_dir=model_dir,
            bench_root=bench_root,
            numa_node=numa_node,
            pipeline=pipeline,
            device=device,
            device_index=device_index,
            cuda_probe=cuda_probe,
            _skip_partition_init=True,
        )
        self._manifest = BackendManifest(
            architecture="bridge_mllm_dit",
            model_family="internvl_u",
            num_expert_layers=int(self._inner.num_expert_layers),
            supports_vmm_kv_cache=False,
            supports_stream_transfer=False,
            supports_cow_cfg=False,
            supports_gpu_loopback=False,
            quota_reserve_kind="internvl_u",
        )
        self._hooks: RuntimeMemoryHooks | None = None

    @property
    def manifest(self) -> BackendManifest:
        return self._manifest

    @property
    def pipe(self) -> Any:
        return self._inner.pipe

    def build_partition_specs(self, policy: Any, role: str) -> tuple[Any, ...]:
        inner = self._inner
        if getattr(inner.pipe, "generation_decoder", None) is None:
            return ()
        is_static_fission = getattr(policy, "routing_mode", "") in ("static_nccl_fission", "twostage_shm")
        raw_frac = getattr(policy, "gpu_memory_fraction", None)
        raw_quota = getattr(policy, "gpu_memory_quota_mib", None)
        quota_constrained = bool(
            (raw_quota is not None and float(raw_quota) > 0.0)
            or (raw_frac is not None and float(raw_frac) < 0.999)
        )
        dec_spec = build_internvlu_decoder_partition(
            inner.pipe,
            super_handle_mib=policy.super_handle_mib,
            wrap_vae=bool(policy.use_scoped_vae and quota_constrained),
            install_module_hooks=bool(quota_constrained),
            vae_encode_restore="none",
            vae_output_cloner=_clone_diffusers_output,
        )
        inner.num_expert_layers = dec_spec.num_layers
        self._manifest = BackendManifest(
            architecture="bridge_mllm_dit",
            model_family="internvl_u",
            num_expert_layers=int(dec_spec.num_layers),
            supports_vmm_kv_cache=False,
            supports_stream_transfer=False,
            supports_cow_cfg=False,
            supports_gpu_loopback=False,
            quota_reserve_kind="internvl_u",
        )
        copage_vlm = bool((not is_static_fission) and policy.use_tripool_vmm and policy.use_expert_pager and quota_constrained)
        naive_offload_vlm = bool((not is_static_fission) and policy.use_naive_offload and quota_constrained)
        if (copage_vlm or naive_offload_vlm) and getattr(inner.pipe, "vlm", None) is not None:
            use_topo_vlm = bool(
                copage_vlm
                and str(policy.routing_mode) == "dual_path"
                and (
                    getattr(policy, "enable_topological_copaging", None) is True
                    or (
                        getattr(policy, "enable_topological_copaging", None) is None
                        and os.environ.get("MORPHSERVE_ENABLE_TOPOLOGICAL_COPAGING", "1").strip().lower()
                        not in ("0", "false", "no")
                    )
                )
            )
            vlm_spec = build_internvlu_vlm_partition(
                inner.pipe,
                super_handle_mib=policy.super_handle_mib,
                install_module_hooks=False,
                topological_variable_stride=use_topo_vlm,
            )
            return (dec_spec, vlm_spec)
        return (dec_spec,)

    def bind(self, hooks: RuntimeMemoryHooks, policy: Any) -> None:
        self._hooks = hooks
        inner = self._inner
        inner.policy = policy
        inner.device = hooks.device
        inner._cuda_probe = hooks.device_probe
        inner.vmm = hooks.vmm
        inner.pager = hooks.pager
        inner.vlm_pager = hooks.secondary_pager
        inner.naive_offloader = hooks.naive_offloader
        inner.vlm_naive_offloader = hooks.secondary_naive_offloader
        inner.pacer = hooks.pacer
        inner._quota_constrained = bool(hooks.quota_constrained)
        inner._memory_plan = dict(hooks.memory_plan)
        inner._vmm_initial_pool_mib = float(hooks.memory_plan.get("vmm_physical_pool_mib", 0.0) or 0.0)
        inner._external_update_hwm_cb = hooks.update_hwm
        if hooks.budget_coordinator is not None:
            inner.budget = hooks.budget_coordinator
            inner._budget_is_external = True

    def build_budget_plan_spec(self, policy: Any) -> BudgetPlanSpec:
        return _internvlu_budget_plan_spec(policy)

    def context_reclaimable_vmm_bytes(self, ctx_id: str, *, auto_swap: bool) -> int:
        del ctx_id, auto_swap
        return 0

    def clear_all_speculative_loopback_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int:
        del exclude_ctx_ids
        return 0

    def estimate_preempt_ar_demand_bytes(self, ar_msg: dict[str, Any]) -> int:
        del ar_msg
        return 0

    def estimate_preempt_ar_pt_headroom_bytes(self, ar_msg: dict[str, Any]) -> int:
        del ar_msg
        return 0

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        del ctx_id, abort_check
        return {"status": "unsupported"}

    def on_context_pin_acquired(self, ctx_id: str) -> None:
        del ctx_id

    def on_context_pin_released(self, ctx_id: str) -> None:
        del ctx_id

    def on_direct_swap_pin_acquired(self, ctx_id: str) -> None:
        del ctx_id

    def on_direct_swap_pin_released(self, ctx_id: str) -> None:
        del ctx_id

    def warmup(self) -> None:
        self._inner.warmup()

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        return self._inner.prepare_turn(ctx_id, cmd)

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._inner.decode_ar_batch(batch_cmds)

    def execute_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        *,
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        return self._inner.generate_dit(
            ctx_id,
            cmd,
            poll_preempt_cmds=poll_preempt_cmds,
            emit_preempt_ack=emit_preempt_ack,
        )

    def export_transfer_views(
        self,
        ctx_id: str,
        *,
        include_cfg_dup: bool,
        streaming: bool,
    ) -> TransferViewLease:
        import torch

        del include_cfg_dup, streaming
        inner = self._inner
        entry = inner._ctx_store[ctx_id]
        if entry.get("packed_flat") is not None:
            meta = dict(entry["packed_meta"], gh=int(entry.get("gh", 0)), gw=int(entry.get("gw", 0)), has_diff_inp=bool(entry.get("has_diff_inp", True)))
            flat = entry.pop("packed_flat")
        elif "diff_inp" in entry and entry["diff_inp"] is not None:
            raw_meta, flat = pack_internvlu_bridge_state(entry["diff_inp"], device=inner.device)
            meta = dict(raw_meta, gh=int(entry.get("gh", 0)), gw=int(entry.get("gw", 0)), has_diff_inp=True)
        else:
            flat = torch.empty((0,), dtype=torch.uint8, device=inner.device)
            meta = {"total_bytes": 0, "tree": {}, "gh": int(entry.get("gh", 0)), "gw": int(entry.get("gw", 0)), "has_diff_inp": False}
        total_b = int(meta["total_bytes"])
        logical_b = total_b if meta.get("has_diff_inp", True) else max(total_b, int(entry.get("bridge_bytes", 0)))
        meta.update({
            "logical_bytes": logical_b,
            "prompt": str(entry.get("prompt", "")),
            "history": [[str(q), str(a)] for q, a in (entry.get("history") or [])],
        })
        views = [flat] if int(flat.numel()) > 0 else []
        return TransferViewLease(meta=meta, views=views, is_host_swapped=False)

    def import_transfer_views(
        self,
        new_ctx_id: str,
        meta: dict[str, Any],
        raw_payload: Any = None,
        *,
        streaming: bool,
    ) -> TransferViewLease:
        inner = self._inner
        has_diff_inp = bool(meta.get("has_diff_inp", bool(meta.get("tree")) or ("gh" in meta and "gw" in meta)))
        total_b = int(meta.get("total_bytes", 0))
        logical_b = total_b if has_diff_inp else int(meta.get("logical_bytes", total_b))

        def _build_entry(diff_inp: dict[str, Any] | None) -> dict[str, Any]:
            ent: dict[str, Any] = {
                "prompt": str(meta.get("prompt", "")),
                "history": [
                    (str(p[0]), str(p[1]))
                    for p in (meta.get("history") or [])
                    if isinstance(p, (list, tuple)) and len(p) >= 2
                ],
                "images": [],
                "bridge_bytes": logical_b,
            }
            if has_diff_inp and diff_inp is not None:
                ent["diff_inp"] = diff_inp
                ent["gh"] = int(meta["gh"])
                ent["gw"] = int(meta["gw"])
            return ent

        if raw_payload is not None and not streaming:
            diff_inp = unpack_internvlu_bridge_state(meta, raw_payload) if has_diff_inp else None

            def _commit_packed() -> int:
                inner._ctx_store[new_ctx_id] = _build_entry(diff_inp)
                return logical_b

            return TransferViewLease(meta=dict(meta), views=[], commit=_commit_packed, abort=lambda: None)

        import torch

        buf = torch.empty((total_b,), dtype=torch.uint8, device=inner.device)

        def _commit_stream() -> int:
            diff_inp = unpack_internvlu_bridge_state(meta, buf) if has_diff_inp else None
            inner._ctx_store[new_ctx_id] = _build_entry(diff_inp)
            return logical_b

        return TransferViewLease(
            meta=dict(meta),
            views=[buf] if total_b > 0 else [],
            commit=_commit_stream,
            abort=lambda: None,
        )

    def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
        return 0, False

    def restore_context(self, ctx_id: str) -> bool:
        return False

    def release_context(self, ctx_id: str, *, stream_ptr: int | None = None) -> int:
        self._inner._ctx_store.pop(ctx_id, None)
        return 0

    def has_context(self, ctx_id: str) -> bool:
        return ctx_id in self._inner._ctx_store

    def context_ids(self) -> list[str]:
        return list(self._inner._ctx_store.keys())

    def context_logical_bytes(self, ctx_id: str) -> int:
        entry = self._inner._ctx_store.get(ctx_id)
        return int(entry.get("bridge_bytes", 0)) if entry is not None else 0

    def context_is_swapped(self, ctx_id: str) -> bool:
        return False

    def extra_stats(self) -> dict[str, Any]:
        inner = self._inner
        return {
            "transient_expert_reloads": int(inner._transient_expert_reloads),
            "vmm_expert_reloads_after_eviction": int(inner._transient_expert_reloads),
            "vmm_expert_reload_layers": int(inner._transient_expert_reload_layers),
        }

    def reset_extra_stats(self) -> None:
        self._inner._transient_expert_reloads = 0
        self._inner._transient_expert_reload_layers = 0

    def close(self) -> None:
        inner = self._inner
        inner._ctx_store.clear()
        inner.pager = None
        inner.vlm_pager = None
        inner.naive_offloader = None
        inner.vlm_naive_offloader = None
        inner.fission_dropper = None
        inner.vmm = None
