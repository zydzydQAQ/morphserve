"""Lazy Layer 3 `ModelBackendRegistry` mapping `model_family` to legacy adapters or `UnifiedModelRuntime`."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable

from morphserve.vmm import TriPoolVMM

from .backend_seam import ModelBackendAdapter
from .base import CPTGModelAdapter
from .device_probe import CudaGpuDeviceProbe, FakeGpuDeviceProbe
from .runtime import UnifiedModelRuntime


def resolve_use_unified_runtime(explicit: bool | None = None) -> bool:
    """Resolve whether to instantiate `UnifiedModelRuntime` (explicit arg overrides `MORPHSERVE_USE_UNIFIED_RUNTIME`)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("MORPHSERVE_USE_UNIFIED_RUNTIME", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return False


@dataclass(frozen=True, slots=True)
class ModelBuildRequest:
    """Immutable specification passed into `ModelBackendRegistry.build` to construct one worker adapter."""

    rank: int
    policy: Any
    model_dir: Path = Path(".")
    bench_root: Path = Path(".")
    numa_node: int = 0
    device_index: int | None = None
    use_unified_runtime: bool = False
    cuda_probe: Any | None = None
    vmm_factory: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rank", int(self.rank))
        object.__setattr__(self, "numa_node", int(self.numa_node))
        if not isinstance(self.model_dir, Path):
            object.__setattr__(self, "model_dir", Path(self.model_dir))
        if not isinstance(self.bench_root, Path):
            object.__setattr__(self, "bench_root", Path(self.bench_root))
        if self.device_index is not None:
            object.__setattr__(self, "device_index", int(self.device_index))
        object.__setattr__(self, "use_unified_runtime", bool(self.use_unified_runtime))

    @property
    def effective_device_index(self) -> int:
        return self.rank if self.device_index is None else self.device_index


@dataclass(frozen=True, slots=True)
class _RegistryEntry:
    legacy_factory: Callable[[ModelBuildRequest], CPTGModelAdapter]
    backend_factory: Callable[[ModelBuildRequest], ModelBackendAdapter]


def _simulated_vmm_factory(**kwargs: Any) -> TriPoolVMM:
    return TriPoolVMM(simulated=True, **kwargs)


class ModelBackendRegistry:
    """Pluggable Layer 3 factory registry decoupling Layer 2 workers from concrete model classes."""

    def __init__(self) -> None:
        self._entries: dict[str, _RegistryEntry] = {}

    def register(
        self,
        family: str,
        *,
        legacy_factory: Callable[[ModelBuildRequest], CPTGModelAdapter],
        backend_factory: Callable[[ModelBuildRequest], ModelBackendAdapter],
    ) -> None:
        key = str(family).strip().lower()
        if not key:
            raise ValueError("model family name must be non-empty")
        self._entries[key] = _RegistryEntry(
            legacy_factory=legacy_factory,
            backend_factory=backend_factory,
        )

    def families(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries.keys()))

    def build(
        self,
        req: ModelBuildRequest,
        *,
        family_override: str | None = None,
    ) -> CPTGModelAdapter:
        raw_family = family_override if family_override is not None else getattr(req.policy, "model_family", None)
        key = str(raw_family).strip().lower() if raw_family is not None else ""
        entry = self._entries.get(key)
        if entry is None:
            raise ValueError(
                f"unsupported model_family={raw_family!r}; registered={list(self.families())}"
            )
        if not req.use_unified_runtime:
            return entry.legacy_factory(req)

        backend = entry.backend_factory(req)
        eff_dev = req.effective_device_index
        if req.cuda_probe is not None:
            probe = req.cuda_probe
        elif key == "synthetic":
            probe = FakeGpuDeviceProbe(is_cuda=False, device_index=eff_dev)
        else:
            probe = CudaGpuDeviceProbe(device_index=eff_dev)

        if req.vmm_factory is not None:
            vmm_fac: Callable[..., Any] | None = req.vmm_factory
        elif key == "synthetic":
            vmm_fac = _simulated_vmm_factory
        else:
            vmm_fac = None

        return UnifiedModelRuntime(
            rank=req.rank,
            policy=req.policy,
            backend=backend,
            cuda_probe=probe,
            vmm_factory=vmm_fac,
            numa_node=req.numa_node,
        )


def _bagel_legacy_factory(req: ModelBuildRequest) -> CPTGModelAdapter:
    from . import bagel_adapter

    return bagel_adapter.BagelCPTGAdapter(
        rank=req.rank,
        policy=req.policy,
        model_dir=req.model_dir,
        bench_root=req.bench_root,
        numa_node=req.numa_node,
        device_index=req.effective_device_index,
        cuda_probe=req.cuda_probe,
    )


def _bagel_backend_factory(req: ModelBuildRequest) -> ModelBackendAdapter:
    from . import bagel_adapter

    return bagel_adapter.VllmOmniBagelAdapter(
        rank=req.rank,
        policy=req.policy,
        model_dir=req.model_dir,
        bench_root=req.bench_root,
        numa_node=req.numa_node,
        device_index=req.effective_device_index,
        cuda_probe=req.cuda_probe,
    )


def _internvlu_legacy_factory(req: ModelBuildRequest) -> CPTGModelAdapter:
    from . import internvl_u_adapter

    return internvl_u_adapter.InternVLUCPTGAdapter(
        rank=req.rank,
        policy=req.policy,
        model_dir=req.model_dir,
        bench_root=req.bench_root,
        numa_node=req.numa_node,
        device_index=req.effective_device_index,
        cuda_probe=req.cuda_probe,
    )


def _internvlu_backend_factory(req: ModelBuildRequest) -> ModelBackendAdapter:
    from . import internvl_u_adapter

    return internvl_u_adapter.InternVLUAdapter(
        rank=req.rank,
        policy=req.policy,
        model_dir=req.model_dir,
        bench_root=req.bench_root,
        numa_node=req.numa_node,
        device_index=req.effective_device_index,
        cuda_probe=req.cuda_probe,
    )


def _synthetic_legacy_factory(req: ModelBuildRequest) -> CPTGModelAdapter:
    from .base import SyntheticCPTGAdapter

    return SyntheticCPTGAdapter(rank=req.rank, policy=req.policy)


def _synthetic_backend_factory(req: ModelBuildRequest) -> ModelBackendAdapter:
    from .backend_seam import SyntheticModelAdapter

    raw_arch = str(getattr(req.policy, "cptg_architecture", "tight_mot"))
    arch = "bridge_mllm_dit" if raw_arch == "bridge_mllm_dit" else "tight_mot"
    super_mib = int(getattr(req.policy, "super_pool_mib", 256) or 256)
    n_layers = max(1, min(4, super_mib // 64)) if super_mib > 0 else 4
    return SyntheticModelAdapter(
        architecture=arch,  # type: ignore[arg-type]
        model_family="synthetic",
        num_expert_layers=n_layers,
        layer_stride_mib=16,
        quota_reserve_kind="none",
        kv_turn_bytes=4 * 1024 * 1024,
    )


def _create_default_registry() -> ModelBackendRegistry:
    registry = ModelBackendRegistry()
    registry.register(
        "bagel",
        legacy_factory=_bagel_legacy_factory,
        backend_factory=_bagel_backend_factory,
    )
    registry.register(
        "internvl_u",
        legacy_factory=_internvlu_legacy_factory,
        backend_factory=_internvlu_backend_factory,
    )
    registry.register(
        "synthetic",
        legacy_factory=_synthetic_legacy_factory,
        backend_factory=_synthetic_backend_factory,
    )
    return registry


DEFAULT_MODEL_REGISTRY = _create_default_registry()


def build_worker_adapter(
    req: ModelBuildRequest,
    *,
    registry: ModelBackendRegistry | None = None,
    family_override: str | None = None,
) -> CPTGModelAdapter:
    """Build a worker `CPTGModelAdapter` via `registry` (defaults to `DEFAULT_MODEL_REGISTRY`)."""
    eff_registry = DEFAULT_MODEL_REGISTRY if registry is None else registry
    return eff_registry.build(req, family_override=family_override)


__all__ = [
    "DEFAULT_MODEL_REGISTRY",
    "ModelBackendRegistry",
    "ModelBuildRequest",
    "build_worker_adapter",
    "resolve_use_unified_runtime",
]
