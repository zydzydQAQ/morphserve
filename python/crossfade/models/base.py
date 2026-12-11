"""Narrow `ModelBackend` protocol separating model weights/forward passes from `ModelWorker`."""

from __future__ import annotations

from typing import Any, Protocol

from ..runtime.memory import HbmBudgetManager, ModelMemoryProfile
from ..runtime.preempt import PreemptionController
from ..runtime.vmm import H2dLock, NumaMirror, TriPoolVmm


class ModelBackend(Protocol):
    """Contract implemented directly by `BagelBackend`, `InternVLUBackend`, and `SyntheticBackend`."""

    device_index: int

    def memory_profile(self) -> ModelMemoryProfile: ...
    def num_dit_layers(self) -> int: ...
    def sublayer_boundary_modules(self) -> list[Any]: ...
    def total_mirror_bytes(self) -> int: ...
    def resident_alpha(self) -> float: ...
    def supports_stream_transfer(self) -> bool: ...
    def attach_expert_mirror(
        self, mirror: NumaMirror | None, *, populate: bool, pacer: H2dLock | None = None
    ) -> None: ...

    def bind_runtime(
        self,
        *,
        vmm: TriPoolVmm | None,
        budget: HbmBudgetManager,
        preempt: PreemptionController,
        pacer: H2dLock | None,
        defer_expert_bind: bool = False,
    ) -> None: ...

    def warmup(self) -> None: ...

    def run_ar(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]: ...

    def begin_ar_decode(
        self,
        *,
        ctx_id: str,
        prompt: str,
        image_paths: tuple[str, ...] = (),
        use_prev_image: bool = False,
        max_tokens: int = 48,
        prepare_for_dit: bool = False,
    ) -> dict[str, Any]: ...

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
    ) -> dict[str, Any]: ...

    def pack_context(self, ctx_id: str, *, release_after_pack: bool = False) -> tuple[bytes, dict[str, Any]]: ...
    def unpack_context(self, new_ctx_id: str, raw: bytes, meta: dict[str, Any]) -> None: ...
    def mark_thinking(self, ctx_id: str) -> None: ...
    def release_context(self, ctx_id: str) -> None: ...
    def peak_reserved_mib(self) -> float: ...
    def close(self) -> None: ...
