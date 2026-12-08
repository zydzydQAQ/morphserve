"""Seam 2 narrow `ModelBackendAdapter` contract, `TransferViewLease`, `RuntimeMemoryHooks`, and `SyntheticModelAdapter`."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from morphserve._core import bagel_quota_cuda_reserve_mib, internvlu_quota_cuda_reserve_mib
from morphserve.vmm import BudgetPlanSpec, ExpertPartitionSpec, LayerPackPlan, ParamSlice

from .base import NeedsMainThreadRecomputeError, SyntheticOutOfMemoryError
from .device_probe import GpuDeviceProbe

MIB = 1024**2


@dataclass(frozen=True, slots=True)
class BackendManifest:
    """Static architectural capabilities declared once by a `ModelBackendAdapter`."""

    architecture: Literal["tight_mot", "bridge_mllm_dit"]
    model_family: str
    num_expert_layers: int
    supports_vmm_kv_cache: bool
    supports_stream_transfer: bool
    supports_cow_cfg: bool
    supports_gpu_loopback: bool
    quota_reserve_kind: Literal["bagel", "internvl_u", "none"]


@dataclass(frozen=True, slots=True)
class TransferViewLease:
    """Single zero-copy transfer primitive unifying packed (`PACK_CTX`/`UNPACK_CTX`) and chunked-stream wire I/O."""

    meta: dict[str, Any]
    views: list[Any]
    is_host_swapped: bool = False
    commit: Callable[[], int] | None = None
    abort: Callable[[], None] | None = None


@dataclass(slots=True)
class RuntimeMemoryHooks:
    """Flat pre-bound runtime callbacks injected ONCE at `bind_runtime_resources()` (zero per-layer overhead)."""

    device: Any
    device_probe: GpuDeviceProbe
    vmm: Any | None
    pager: Any | None
    secondary_pager: Any | None
    naive_offloader: Any | None
    pacer: Any | None
    quota_constrained: bool
    memory_plan: dict[str, Any]
    update_hwm: Callable[[], None]
    evict_idle_kv: Callable[..., int]
    reclaim_for_oom: Callable[..., bool]
    available_kv_bytes: Callable[..., int]
    reported_kv_free_bytes: Callable[[], int]
    reported_pt_free_bytes: Callable[[], int | None]
    drain_pending_releases: Callable[[], int]
    budget_coordinator: Any | None = None
    secondary_naive_offloader: Any | None = None


@dataclass
class SessionSlot:
    """Generic per-context slot record tracked by model backends."""

    ctx_id: str
    payload: Any
    logical_bytes: int = 0
    is_swapped: bool = False
    is_dropped_for_recompute: bool = False


@runtime_checkable
class StreamTransferBackend(Protocol):
    """Capability protocol for backends supporting zero-copy chunked streaming over `TransferViewLease`."""

    @property
    def manifest(self) -> BackendManifest: ...

    def export_transfer_views(
        self,
        ctx_id: str,
        *,
        include_cfg_dup: bool,
        streaming: bool,
    ) -> TransferViewLease: ...

    def import_transfer_views(
        self,
        new_ctx_id: str,
        meta: dict[str, Any],
        raw_payload: Any = None,
        *,
        streaming: bool,
    ) -> TransferViewLease: ...


@runtime_checkable
class ModelBackendAdapter(Protocol):
    """Narrow model-specific backend contract plugged into `UnifiedModelRuntime`."""

    @property
    def manifest(self) -> BackendManifest: ...

    def build_partition_specs(self, policy: Any, role: str) -> tuple[Any, ...]: ...

    def bind(self, hooks: RuntimeMemoryHooks, policy: Any) -> None: ...

    def warmup(self) -> None: ...

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int: ...

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]: ...

    def execute_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        *,
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]: ...

    def export_transfer_views(
        self,
        ctx_id: str,
        *,
        include_cfg_dup: bool,
        streaming: bool,
    ) -> TransferViewLease: ...

    def import_transfer_views(
        self,
        new_ctx_id: str,
        meta: dict[str, Any],
        raw_payload: Any = None,
        *,
        streaming: bool,
    ) -> TransferViewLease: ...

    def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]: ...

    def restore_context(self, ctx_id: str) -> bool: ...

    def release_context(self, ctx_id: str, *, stream_ptr: int | None = None) -> int: ...

    def has_context(self, ctx_id: str) -> bool: ...

    def context_ids(self) -> list[str]: ...

    def context_logical_bytes(self, ctx_id: str) -> int: ...

    def context_is_swapped(self, ctx_id: str) -> bool: ...

    def clear_all_speculative_loopback_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int: ...

    def context_reclaimable_vmm_bytes(self, ctx_id: str, *, auto_swap: bool) -> int: ...

    def estimate_preempt_ar_demand_bytes(self, cmd: dict[str, Any]) -> int: ...

    def estimate_preempt_ar_pt_headroom_bytes(self, cmd: dict[str, Any]) -> int: ...

    def build_budget_plan_spec(self, policy: Any) -> Any: ...

    def speculative_prewarm_loopback(
        self,
        ctx_id: str,
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]: ...

    def on_context_pin_acquired(self, ctx_id: str) -> None: ...

    def on_context_pin_released(self, ctx_id: str) -> None: ...

    def on_direct_swap_pin_acquired(self, ctx_id: str) -> None: ...

    def on_direct_swap_pin_released(self, ctx_id: str) -> None: ...

    def extra_stats(self) -> dict[str, Any]: ...

    def reset_extra_stats(self) -> None: ...

    def close(self) -> None: ...


@dataclass
class _SyntheticSessionPayload:
    turns_prepared: int = 0
    prompt_history: list[str] = field(default_factory=list)
    last_image_tag: str | None = None
    kv_region_id: int | None = None
    swapped_bytes: int = 0
    used_host_bundle: bool = False


def _bytes_to_view(raw: bytes, *, prefer_torch: bool = True) -> Any:
    if prefer_torch:
        try:
            import torch

            if not raw:
                return torch.empty((0,), dtype=torch.uint8)
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        except ImportError:
            pass
    return bytearray(raw)


def _alloc_empty_view(nbytes: int, *, prefer_torch: bool = True) -> Any:
    nb = max(0, int(nbytes))
    if prefer_torch:
        try:
            import torch

            return torch.empty((nb,), dtype=torch.uint8)
        except ImportError:
            pass
    return bytearray(nb)


def _view_to_bytes(view: Any) -> bytes:
    if hasattr(view, "detach"):
        return bytes(view.detach().cpu().numpy().tobytes())
    return bytes(view)


class SyntheticModelAdapter:
    """Pure-Python/CPU `ModelBackendAdapter` supporting `tight_mot` & `bridge_mllm_dit`, TriPool-VMM KV, LRU swap/recompute, and deterministic OOM injection."""

    def __init__(
        self,
        *,
        architecture: Literal["tight_mot", "bridge_mllm_dit"] = "tight_mot",
        model_family: str | None = None,
        num_expert_layers: int | None = None,
        layer_stride_mib: int | None = None,
        quota_reserve_kind: Literal["bagel", "internvl_u", "none"] | None = None,
        kv_turn_bytes: int = 16 * MIB,
        max_kv_region_mib: int = 64,
        dit_step_sleep_s: float = 0.0,
        fail_once_oom: bool = False,
        oom_prompts: tuple[str, ...] = (),
        emit_partition_specs: bool = True,
        use_torch_views: bool = True,
    ) -> None:
        self._arch: Literal["tight_mot", "bridge_mllm_dit"] = architecture
        is_bridge = architecture == "bridge_mllm_dit"
        eff_family = model_family or ("internvl_u" if is_bridge else "bagel")
        eff_layers = (20 if is_bridge else 28) if num_expert_layers is None else int(num_expert_layers)
        self._layer_stride_mib = (192 if is_bridge else 448) if layer_stride_mib is None else int(layer_stride_mib)
        eff_quota: Literal["bagel", "internvl_u", "none"] = (
            quota_reserve_kind if quota_reserve_kind is not None else ("internvl_u" if is_bridge else "bagel")
        )
        self._manifest = BackendManifest(
            architecture=architecture,
            model_family=eff_family,
            num_expert_layers=eff_layers,
            supports_vmm_kv_cache=(not is_bridge),
            supports_stream_transfer=(not is_bridge),
            supports_cow_cfg=(not is_bridge),
            supports_gpu_loopback=(not is_bridge),
            quota_reserve_kind=eff_quota,
        )
        self._kv_turn_bytes = max(2 * MIB, int(kv_turn_bytes))
        self._max_kv_region_bytes = max(2 * MIB, int(max_kv_region_mib) * MIB)
        self._dit_step_sleep_s = float(dit_step_sleep_s)
        self._oom_prompts = tuple(oom_prompts)
        self._emit_partition_specs = bool(emit_partition_specs)
        self._use_torch_views = bool(use_torch_views)

        self._hooks: RuntimeMemoryHooks | None = None
        self._policy: Any = None
        self._slots: dict[str, SessionSlot] = {}
        self._oom_injections: dict[str, tuple[int, BaseException | None]] = {}
        if fail_once_oom:
            self.inject_oom_once(op="any")
        self._recompute_restores = 0
        self._recompute_total_ms = 0.0
        self._transient_expert_reloads = 0
        self._transient_expert_reload_layers = 0

    @property
    def manifest(self) -> BackendManifest:
        return self._manifest

    def inject_oom_once(self, *, op: str = "any", exc: BaseException | None = None) -> None:
        self.inject_oom_sequence(op=op, count=1, exc=exc)

    def inject_oom_sequence(self, *, op: str = "any", count: int = 1, exc: BaseException | None = None) -> None:
        self._oom_injections[str(op)] = (max(0, int(count)), exc)

    def _consume_injected_oom(self, op: str, prompt: str = "") -> None:
        for key in (op, "any"):
            rem, exc = self._oom_injections.get(key, (0, None))
            if rem > 0:
                self._oom_injections[key] = (rem - 1, exc)
                if exc is not None:
                    raise exc
                raise SyntheticOutOfMemoryError(f"synthetic injected OOM on {op}")
        if prompt and any(tag in prompt for tag in self._oom_prompts):
            raise SyntheticOutOfMemoryError(f"synthetic OOM on prompt={prompt!r}")

    def build_partition_specs(self, policy: Any, role: str) -> tuple[Any, ...]:
        if not self._emit_partition_specs or self._manifest.num_expert_layers <= 0:
            return ()
        if not (
            getattr(policy, "use_expert_pager", False)
            or getattr(policy, "use_naive_offload", False)
            or getattr(policy, "routing_mode", "") in ("static_nccl_fission", "twostage_shm")
        ):
            return ()
        stride_b = max(64, int(self._layer_stride_mib)) * MIB
        plans = [
            LayerPackPlan(
                layer_idx=lid,
                used_bytes=4096,
                params=[ParamSlice(name=f"layer{lid}.w", offset=0, nbytes=4096, shape=(2048,), dtype_str="bf16")],
            )
            for lid in range(self._manifest.num_expert_layers)
        ]
        spec = ExpertPartitionSpec(
            name=f"syn_{self._manifest.architecture}",
            plans=plans,
            layer_stride_bytes=stride_b,
            hook_modules=[],
            vae_module=None,
            install_module_hooks=False,
            vae_encode_restore="none",
        )
        return (spec,)

    def bind(self, hooks: RuntimeMemoryHooks, policy: Any) -> None:
        self._hooks = hooks
        self._policy = policy

    def warmup(self) -> None:
        return None

    def _ensure_vmm_region(self, slot: SessionSlot) -> None:
        vmm = self._hooks.vmm if self._hooks is not None else None
        if vmm is None or not self._manifest.supports_vmm_kv_cache:
            return
        if not callable(getattr(vmm, "kv_region_alloc", None)):
            return
        payload: _SyntheticSessionPayload = slot.payload
        needed = max(2 * MIB, min(self._max_kv_region_bytes, max(2 * MIB, int(slot.logical_bytes))))
        if payload.kv_region_id is None:
            payload.kv_region_id = int(vmm.kv_region_alloc(self._max_kv_region_bytes))
        elif slot.is_swapped and callable(getattr(vmm, "kv_region_swap_in", None)):
            vmm.kv_region_swap_in(payload.kv_region_id)
        vmm.kv_region_ensure(payload.kv_region_id, needed)
        slot.is_swapped = False
        payload.swapped_bytes = 0

    def prepare_turn(self, ctx_id: str, cmd: dict[str, Any]) -> int:
        prompt = str(cmd.get("prompt", ""))
        self._consume_injected_oom("prepare_turn", prompt=prompt)
        slot = self._slots.get(ctx_id)
        if slot is None:
            payload = _SyntheticSessionPayload()
            slot = SessionSlot(ctx_id=ctx_id, payload=payload, logical_bytes=0)
            self._slots[ctx_id] = slot
        else:
            payload = slot.payload
            if slot.is_swapped or slot.is_dropped_for_recompute:
                self.restore_context(ctx_id)

        payload.turns_prepared += 1
        payload.prompt_history.append(prompt)
        if self._arch == "bridge_mllm_dit":
            slot.logical_bytes = (24 * MIB) if bool(cmd.get("prepare_for_dit", False)) else (2 * MIB)
        else:
            slot.logical_bytes += self._kv_turn_bytes
        self._ensure_vmm_region(slot)
        return int(slot.logical_bytes)

    def decode_ar_batch(self, batch_cmds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not batch_cmds:
            return []
        self._consume_injected_oom("decode_ar_batch")
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        for idx, cmd in enumerate(batch_cmds):
            cid = str(cmd["ctx_id"])
            if not cmd.get("_skip_prepare", False):
                self.prepare_turn(cid, cmd)
            slot = self._slots[cid]
            if slot.is_swapped or slot.is_dropped_for_recompute:
                self.restore_context(cid)
            payload: _SyntheticSessionPayload = slot.payload
            n_tok = max(1, min(int(cmd.get("max_ar_tokens", 8)), 16))
            slot.logical_bytes += n_tok * 4096
            self._ensure_vmm_region(slot)
            tail = payload.prompt_history[-1] if payload.prompt_history else ""
            results.append({
                "text": f"syn_ar({tail[:32]}):{n_tok}",
                "tokens": n_tok,
                "ttft_ms": round(12.0 + idx * 1.5, 2),
                "tpots_ms": [18.0] * max(0, n_tok - 1),
                "kv_bytes": int(slot.logical_bytes),
                "batched_width": len(batch_cmds),
            })
        _ = t0
        return results

    def execute_dit(
        self,
        ctx_id: str,
        cmd: dict[str, Any],
        *,
        poll_preempt_cmds: Callable[[], list[dict[str, Any]]] | None = None,
        emit_preempt_ack: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        self._consume_injected_oom("execute_dit", prompt=str(cmd.get("prompt", "")))
        slot = self._slots[ctx_id]
        if slot.is_swapped or slot.is_dropped_for_recompute:
            self.restore_context(ctx_id)
        self._ensure_vmm_region(slot)
        payload: _SyntheticSessionPayload = slot.payload
        steps = max(1, min(int(cmd.get("dit_steps", 4)), 6))
        yield_count = 0
        t0 = time.perf_counter()

        preempt_mode = str(getattr(self._policy, "preemption_mode", "non_preemptive")) if self._policy is not None else "non_preemptive"
        pager = self._hooks.pager if self._hooks is not None else None
        vmm = self._hooks.vmm if self._hooks is not None else None
        vmm_st0 = vmm.stats_dict() if (pager is not None and vmm is not None and callable(getattr(vmm, "stats_dict", None))) else None

        def _denoise() -> None:
            nonlocal yield_count
            for _ in range(steps):
                if self._dit_step_sleep_s > 0.0:
                    time.sleep(self._dit_step_sleep_s)
                if poll_preempt_cmds is not None and emit_preempt_ack is not None and preempt_mode != "non_preemptive":
                    urgent = poll_preempt_cmds()
                    if urgent:
                        ar_outs = self.decode_ar_batch(urgent)
                        yield_count += 1
                        for ar_msg, ar_out in zip(urgent, ar_outs):
                            emit_preempt_ack({
                                "cmd_id": ar_msg["cmd_id"],
                                "status": "ok",
                                "ctx_id": str(ar_msg["ctx_id"]),
                                "preempted_mid_dit": True,
                                **ar_out,
                            })

        loaded_layers = 0
        h2d_weight_bytes = 0
        if pager is not None and vmm is not None and callable(getattr(pager, "generation_mode", None)):
            with pager.generation_mode(prefetch_all=True):
                _denoise()
            if vmm_st0 is not None:
                vmm_st1 = vmm.stats_dict()
                loaded_layers = max(
                    0,
                    int(vmm_st1.get("expert_prefetch_layers_completed", 0)) - int(vmm_st0.get("expert_prefetch_layers_completed", 0)),
                )
                h2d_weight_bytes = max(
                    0,
                    int(vmm_st1.get("expert_h2d_bytes_total", 0)) - int(vmm_st0.get("expert_h2d_bytes_total", 0)),
                )
                if loaded_layers > 0:
                    self._transient_expert_reloads += 1
                    self._transient_expert_reload_layers += loaded_layers
        else:
            _denoise()

        img_tag = f"img_{ctx_id}_{cmd.get('seed', 52)}"
        payload.last_image_tag = img_tag
        if cmd.get("save_tmp_image_path"):
            p = Path(str(cmd["save_tmp_image_path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(img_tag.encode("utf-8"))

        return {
            "status": "ok",
            "ctx_id": ctx_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "h2d_weight_ms": 0.0,
            "loaded_layers": int(loaded_layers),
            "h2d_weight_bytes": int(h2d_weight_bytes),
            "vae_ms": 0.0,
            "preempt_yield_ms": 0.0,
            "kv_bytes": int(slot.logical_bytes),
            "yield_count": int(yield_count),
        }

    def export_transfer_views(
        self,
        ctx_id: str,
        *,
        include_cfg_dup: bool,
        streaming: bool,
    ) -> TransferViewLease:
        slot = self._slots[ctx_id]
        if streaming and slot.is_dropped_for_recompute:
            raise NeedsMainThreadRecomputeError(ctx_id)
        if not streaming and (slot.is_swapped or slot.is_dropped_for_recompute):
            self.restore_context(ctx_id)

        payload: _SyntheticSessionPayload = slot.payload
        mult = 2 if (include_cfg_dup and self._arch == "tight_mot" and payload.turns_prepared > 1) else 1
        wire_logical_b = int(slot.logical_bytes * mult)
        raw = json.dumps(
            {
                "turns_prepared": payload.turns_prepared,
                "base_logical_bytes": int(slot.logical_bytes),
                "logical_bytes": wire_logical_b,
                "prompt_history": list(payload.prompt_history),
                "last_image_tag": payload.last_image_tag,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        view = _bytes_to_view(raw, prefer_torch=self._use_torch_views)
        meta = {
            "total_bytes": len(raw),
            "logical_bytes": wire_logical_b,
            "base_logical_bytes": int(slot.logical_bytes),
            "architecture": self._arch,
        }
        return TransferViewLease(
            meta=meta,
            views=[view],
            is_host_swapped=bool(streaming and slot.is_swapped),
        )

    def import_transfer_views(
        self,
        new_ctx_id: str,
        meta: dict[str, Any],
        raw_payload: Any = None,
        *,
        streaming: bool,
    ) -> TransferViewLease:
        total_b = max(0, int(meta.get("total_bytes", 0)))
        dst_view = _alloc_empty_view(total_b, prefer_torch=self._use_torch_views)
        aborted = {"flag": False}

        def _commit() -> int:
            if aborted["flag"]:
                raise RuntimeError(f"cannot commit aborted TransferViewLease for {new_ctx_id}")
            raw_bytes = _view_to_bytes(dst_view)
            wire_obj = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
            wire_logical_b = int(meta.get("logical_bytes", wire_obj.get("logical_bytes", 0)))
            base_logical_b = int(meta.get("base_logical_bytes", wire_obj.get("base_logical_bytes", wire_logical_b)))
            payload = _SyntheticSessionPayload(
                turns_prepared=int(wire_obj.get("turns_prepared", 1)),
                prompt_history=list(wire_obj.get("prompt_history", [])),
                last_image_tag=wire_obj.get("last_image_tag"),
            )
            slot = SessionSlot(ctx_id=new_ctx_id, payload=payload, logical_bytes=base_logical_b)
            self._slots[new_ctx_id] = slot
            self._ensure_vmm_region(slot)
            return base_logical_b

        def _abort() -> None:
            aborted["flag"] = True

        return TransferViewLease(
            meta=dict(meta),
            views=[dst_view] if total_b > 0 else [],
            commit=_commit,
            abort=_abort,
        )

    def evict_context(self, ctx_id: str, *, mode: str) -> tuple[int, bool]:
        if not self._manifest.supports_vmm_kv_cache:
            return 0, False
        slot = self._slots.get(ctx_id)
        if slot is None or slot.is_swapped or slot.is_dropped_for_recompute or slot.logical_bytes <= 0:
            return 0, False
        payload: _SyntheticSessionPayload = slot.payload
        vmm = self._hooks.vmm if self._hooks is not None else None
        reclaimed = int(slot.logical_bytes)
        if mode == "recompute":
            if vmm is not None and payload.kv_region_id is not None:
                if callable(getattr(vmm, "kv_region_mapped_bytes", None)):
                    reclaimed = max(reclaimed, int(vmm.kv_region_mapped_bytes(payload.kv_region_id)))
                vmm.kv_region_free(payload.kv_region_id)
                payload.kv_region_id = None
            slot.is_dropped_for_recompute = True
            slot.is_swapped = False
            payload.swapped_bytes = 0
            return reclaimed, False

        used_host_bundle = True
        if vmm is not None and payload.kv_region_id is not None:
            rid = payload.kv_region_id
            mapped = int(vmm.kv_region_mapped_bytes(rid)) if callable(getattr(vmm, "kv_region_mapped_bytes", None)) else 0
            valid_b = max(mapped, min(self._max_kv_region_bytes, max(2 * MIB, int(slot.logical_bytes))))
            swap_out_fn = getattr(vmm, "kv_region_swap_out", None)
            if callable(swap_out_fn):
                swap_out_fn(rid, valid_b)
                used_host_bundle = False
            else:
                vmm.kv_region_free(rid)
                payload.kv_region_id = None
            reclaimed = valid_b
        slot.is_swapped = True
        payload.swapped_bytes = reclaimed
        payload.used_host_bundle = bool(used_host_bundle)
        return reclaimed, used_host_bundle

    def restore_context(self, ctx_id: str) -> bool:
        slot = self._slots.get(ctx_id)
        if slot is None:
            return False
        if not slot.is_swapped and not slot.is_dropped_for_recompute:
            return False
        t0 = time.perf_counter()
        payload: _SyntheticSessionPayload = slot.payload
        was_recompute = slot.is_dropped_for_recompute
        was_bundle = bool(slot.is_swapped and payload.used_host_bundle)
        swapped_b = int(payload.swapped_bytes)
        slot.is_dropped_for_recompute = False
        self._ensure_vmm_region(slot)
        slot.is_swapped = False
        payload.swapped_bytes = 0
        payload.used_host_bundle = False
        if was_bundle and self._hooks is not None and self._hooks.budget_coordinator is not None:
            rec_fn = getattr(self._hooks.budget_coordinator, "record_host_swap_in", None)
            if callable(rec_fn):
                rec_fn(swapped_b)
        if was_recompute:
            self._recompute_restores += 1
            self._recompute_total_ms += (time.perf_counter() - t0) * 1000.0
        return True

    def release_context(self, ctx_id: str, *, stream_ptr: int | None = None) -> int:
        slot = self._slots.pop(ctx_id, None)
        if slot is None:
            return 0
        payload: _SyntheticSessionPayload = slot.payload
        freed_host_b = int(payload.swapped_bytes) if (slot.is_swapped and payload.used_host_bundle) else 0
        vmm = self._hooks.vmm if self._hooks is not None else None
        if vmm is not None and payload.kv_region_id is not None:
            if stream_ptr is not None:
                try:
                    vmm.kv_region_free(payload.kv_region_id, stream_ptr=stream_ptr)
                except TypeError:
                    vmm.kv_region_free(payload.kv_region_id)
            else:
                vmm.kv_region_free(payload.kv_region_id)
            payload.kv_region_id = None
        return freed_host_b

    def has_context(self, ctx_id: str) -> bool:
        return ctx_id in self._slots

    def context_ids(self) -> list[str]:
        return list(self._slots.keys())

    def context_logical_bytes(self, ctx_id: str) -> int:
        slot = self._slots.get(ctx_id)
        return int(slot.logical_bytes) if slot is not None else 0

    def context_is_swapped(self, ctx_id: str) -> bool:
        slot = self._slots.get(ctx_id)
        return bool(slot.is_swapped) if slot is not None else False

    def context_is_dropped_for_recompute(self, ctx_id: str) -> bool:
        slot = self._slots.get(ctx_id)
        return bool(slot.is_dropped_for_recompute) if slot is not None else False

    def clear_all_speculative_loopback_caches(self, exclude_ctx_ids: Iterable[str] = ()) -> int:
        del exclude_ctx_ids
        return 0

    def context_reclaimable_vmm_bytes(self, ctx_id: str, *, auto_swap: bool) -> int:
        del auto_swap
        if not self._manifest.supports_vmm_kv_cache:
            return 0
        slot = self._slots.get(ctx_id)
        if slot is None or slot.is_swapped or slot.is_dropped_for_recompute:
            return 0
        return max(0, int(slot.logical_bytes))

    def estimate_preempt_ar_demand_bytes(self, cmd: dict[str, Any]) -> int:
        del cmd
        return 112 * MIB if self._manifest.quota_reserve_kind == "bagel" else 0

    def estimate_preempt_ar_pt_headroom_bytes(self, cmd: dict[str, Any]) -> int:
        del cmd
        return 384 * MIB if self._manifest.quota_reserve_kind == "bagel" else 0

    def build_budget_plan_spec(self, policy: Any) -> BudgetPlanSpec:
        kind = self._manifest.quota_reserve_kind
        if kind == "bagel":
            return BudgetPlanSpec.from_policy(
                policy,
                cuda_reserve_fn=bagel_quota_cuda_reserve_mib,
                default_ar_demand_bytes=112 * MIB,
                default_ar_pt_headroom_bytes=384 * MIB,
            )
        if kind == "internvl_u":
            from .internvl_u_adapter import compute_internvlu_memory_plan

            use_precomputed = bool(getattr(policy, "use_tripool_vmm", False)) and not bool(
                getattr(policy, "kv_vmm_only", False)
            )
            return BudgetPlanSpec.from_policy(
                policy,
                cuda_reserve_fn=internvlu_quota_cuda_reserve_mib,
                precomputed_plan_fn=(compute_internvlu_memory_plan if use_precomputed else None),
            )
        return BudgetPlanSpec.from_policy(policy)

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

    def extra_stats(self) -> dict[str, Any]:
        return {
            "kv_recompute_restores": int(self._recompute_restores),
            "kv_recompute_total_ms": round(float(self._recompute_total_ms), 2),
            "transient_expert_reloads": int(self._transient_expert_reloads),
            "vmm_expert_reloads_after_eviction": int(self._transient_expert_reloads),
            "vmm_expert_reload_layers": int(self._transient_expert_reload_layers),
        }

    def reset_extra_stats(self) -> None:
        self._recompute_restores = 0
        self._recompute_total_ms = 0.0
        self._transient_expert_reloads = 0
        self._transient_expert_reload_layers = 0

    def close(self) -> None:
        for cid in list(self._slots.keys()):
            self.release_context(cid)


__all__ = [
    "BackendManifest",
    "ModelBackendAdapter",
    "RuntimeMemoryHooks",
    "SessionSlot",
    "StreamTransferBackend",
    "SyntheticModelAdapter",
    "TransferViewLease",
]
