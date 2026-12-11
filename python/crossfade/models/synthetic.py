"""Deterministic CPU/simulated `SyntheticBackend` exercising the full `ModelWorker` + `TriPoolVmm` + `PreemptionController` stack."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from ..config import MIB, ClusterConfig
from ..runtime.memory import HbmBudgetManager, ModelMemoryProfile, VaeScopePolicy
from ..runtime.preempt import PreemptionController
from ..runtime.vmm import ExpertPager, ExpertPartitionSpec, H2dLock, LayerPackPlan, NumaMirror, TriPoolVmm, VmmKvCache


class SyntheticBackend:
    """Zero-weight deterministic backend implementing `ModelBackend` for fast end-to-end tests & 2x8 runs."""

    def __init__(
        self,
        *,
        rank: int,
        config: ClusterConfig,
        device_index: int = 0,
        numa_node: int = 0,
        num_layers: int = 8,
        layer_sleep_s: float = 0.001,
    ) -> None:
        self.rank = int(rank)
        self.config = config
        self.device_index = int(device_index)
        self.numa_node = int(numa_node)
        self._num_layers = max(1, int(num_layers))
        self._layer_sleep_s = max(0.0, float(layer_sleep_s))

        self.vmm: TriPoolVmm | None = None
        self.budget: HbmBudgetManager | None = None
        self.preempt: PreemptionController | None = None
        self.pager: ExpertPager | None = None
        self._lock = threading.RLock()
        self._contexts: dict[str, dict[str, Any]] = {}
        self._alpha = config.initial_alphas_map.get(rank, 1.0)

    def memory_profile(self) -> ModelMemoryProfile:
        return ModelMemoryProfile(
            model_family="synthetic",
            cuda_nccl_reserve_mib=64.0,
            default_ar_demand_bytes=2 * MIB,
            vae_scope_policy=VaeScopePolicy(force_always_scope=False),
        )

    def num_dit_layers(self) -> int:
        return self._num_layers

    def sublayer_boundary_modules(self) -> list[Any]:
        return []

    def total_mirror_bytes(self) -> int:
        return self._num_layers * 2 * MIB

    def gen_expert_bytes(self) -> int:
        if self.pager is not None:
            return int(self.pager.total_mirror_bytes)
        return self.total_mirror_bytes()

    def resident_alpha(self) -> float:
        if self.pager is not None and self.pager.vmm is not None:
            return self.pager.resident_alpha()
        return self._alpha

    def supports_stream_transfer(self) -> bool:
        return False

    def attach_expert_mirror(
        self, mirror: NumaMirror | None, *, populate: bool, pacer: H2dLock | None = None
    ) -> None:
        if self.pager is not None and self.vmm is not None and self.pager.expert_id < 0:
            if self.vmm.stats().pool_total_bytes >= self.pager.total_mirror_bytes:
                self.pager.bind(self.vmm, mirror=mirror, populate_mirror=populate, initial_alpha=self._alpha, pacer=pacer)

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
        if vmm is not None and self.config.vmm.use_expert_pager:
            stride_b = max(2 * MIB, self.config.vmm.super_handle_mib * MIB)
            plans = [LayerPackPlan(l, 4096, [], stride_bytes=stride_b) for l in range(self._num_layers)]
            spec = ExpertPartitionSpec(name=f"syn_r{self.rank}", plans=plans, layer_stride_bytes=stride_b)
            self.pager = ExpertPager(spec, numa_node=self.numa_node)
            budget.pager = self.pager
            if (not defer_expert_bind) and vmm.stats().pool_total_bytes >= self._num_layers * stride_b:
                self.pager.bind(vmm, populate_mirror=False, initial_alpha=self._alpha, pacer=pacer)

    def warmup(self) -> None:
        return None

    def _get_or_create_ctx(self, ctx_id: str) -> dict[str, Any]:
        with self._lock:
            ctx = self._contexts.get(ctx_id)
            if ctx is None:
                cache = VmmKvCache(self._num_layers, vmm=self.vmm, max_va_bytes_per_tensor=4 * MIB)
                ctx = {"cache": cache, "history": [], "kv_bytes": 0, "bridge_bytes": 0}
                self._contexts[ctx_id] = ctx
                if self.budget is not None:
                    self.budget.register_cache(ctx_id, cache)
            return ctx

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
        ctx = self._get_or_create_ctx(ctx_id)
        cache: VmmKvCache = ctx["cache"]
        cache.ensure_resident()
        prev_len = cache.seq_len()
        step_counter = [0]

        def _step() -> tuple[int, bool]:
            step_counter[0] += 1
            if self._layer_sleep_s > 0.0:
                time.sleep(self._layer_sleep_s * 0.5)
            tok = 1000 + step_counter[0]
            return tok, step_counter[0] >= max(1, int(max_tokens))

        def _rollback() -> None:
            cache.truncate(prev_len)

        def _finalize(tokens: list[int]) -> dict[str, Any]:
            text = f"syn_r{self.rank}_toks{len(tokens)}:{prompt[:24]}"
            ctx["history"].append((prompt, text))
            ctx["kv_bytes"] = max(4096, len(ctx["history"]) * 1 * MIB)
            ctx["bridge_bytes"] = 512 * 1024 if prepare_for_dit else ctx["bridge_bytes"]
            return {"text": text, "kv_bytes": ctx["kv_bytes"], "bridge_bytes": ctx["bridge_bytes"]}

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
        del prompt, seed, image_paths, use_prev_image
        ctx = self._get_or_create_ctx(ctx_id)
        t0 = time.perf_counter()
        h2d_ms = 0.0
        if self.pager is not None and self.pager.vmm is not None:
            with self.pager.generation_mode() as stall:
                h2d_ms = stall
                self._run_dit_loop(dit_steps, hw_key=(height, width))
        else:
            self._alpha = 1.0
            self._run_dit_loop(dit_steps, hw_key=(height, width))

        t_vae0 = time.perf_counter()
        if self.budget is not None:
            self.budget.scoped_vae_call(lambda: None, is_decode=True, height=height, width=width)
        vae_ms = round((time.perf_counter() - t_vae0) * 1000.0, 2)
        dit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "ok",
            "dit_ms": dit_ms,
            "h2d_weight_ms": h2d_ms,
            "map_ms": float(self.pager.last_map_ms) if self.pager is not None else 0.0,
            "missing_frac": float(self.pager.last_missing_frac) if self.pager is not None else 0.0,
            "vae_ms": vae_ms,
            "kv_bytes": max(4096, ctx["kv_bytes"]),
            "image_path": save_image_path,
        }

    def _run_dit_loop(self, dit_steps: int, *, hw_key: tuple[int, int] = (512, 512)) -> None:
        if self.preempt is not None:
            with self.preempt.dit_session(hw_key=hw_key):
                for _step in range(max(1, int(dit_steps))):
                    for lidx in range(self._num_layers):
                        if self.pager is not None:
                            self.pager.wait_layer(lidx)
                        if self._layer_sleep_s > 0.0:
                            time.sleep(self._layer_sleep_s)
                        self.preempt.maybe_yield(lidx, step_boundary=False)
                    self.preempt.maybe_yield(self._num_layers - 1, step_boundary=True)
            return
        for _step in range(max(1, int(dit_steps))):
            for lidx in range(self._num_layers):
                if self.pager is not None:
                    self.pager.wait_layer(lidx)
                if self._layer_sleep_s > 0.0:
                    time.sleep(self._layer_sleep_s)

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]:
        with self._lock:
            ctx = self._contexts.get(ctx_id)
            payload = {
                "history": list(ctx["history"]) if ctx else [],
                "kv_bytes": int(ctx["kv_bytes"]) if ctx else 4096,
                "bridge_bytes": int(ctx["bridge_bytes"]) if ctx else 0,
            }
        raw = json.dumps(payload).encode("utf-8")
        if release_after_pack:
            self.release_context(ctx_id)
        return raw, {"total_bytes": len(raw), "logical_bytes": payload["kv_bytes"]}

    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None:
        del meta
        data = json.loads(raw.decode("utf-8")) if raw else {}
        ctx = self._get_or_create_ctx(new_ctx_id)
        ctx["history"] = list(data.get("history") or ())
        ctx["kv_bytes"] = int(data.get("kv_bytes", 4096))
        ctx["bridge_bytes"] = int(data.get("bridge_bytes", 0))

    def mark_thinking(self, ctx_id: str) -> None:
        with self._lock:
            ctx = self._contexts.get(ctx_id)
        if ctx is not None and self.config.vmm.kv_eviction_mode != "recompute":
            ctx["cache"].mark_thinking(trigger_watermark=False)

    def release_context(self, ctx_id: str) -> None:
        with self._lock:
            ctx = self._contexts.pop(ctx_id, None)
        if ctx is not None:
            ctx["cache"].close()

    def peak_reserved_mib(self) -> float:
        return 64.0

    def close(self) -> None:
        with self._lock:
            for ctx in self._contexts.values():
                ctx["cache"].close()
            self._contexts.clear()
        if self.pager is not None:
            self.pager.close()
