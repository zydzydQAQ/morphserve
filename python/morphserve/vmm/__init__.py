"""MorphServe Module 1: TriPool-VMM Python bindings, HbmBudgetCoordinator, VmmNaiveCache, and LayerExpertPager."""

from .allocator_scope import (
    AllocatorScopeCollisionError,
    AllocatorScopeController,
)
from .budget_coordinator import (
    EvictableStoreAdapter,
    HbmBudgetCoordinator,
)
from .device_probe import (
    CudaGpuDeviceProbe,
    FakeGpuDeviceProbe,
    GpuDeviceProbe,
)
from .kv_cache import DEFAULT_MAX_KV_TOKENS, VmmNaiveCache
from .memory_planner import (
    BudgetPlanSpec,
    HbmMemoryPlan,
    RuntimeBudgetPlanResult,
    compute_vmm_available_kv_bytes,
    plan_runtime_memory_budget,
)
from .oom import is_oom_exception, is_vmm_oom_exception
from .pager import (
    ALIGN_BYTES,
    ExpertPartitionSpec,
    LayerExpertPager,
    LayerPackPlan,
    NaiveHostOffloader,
    ParamFilterSpec,
    ParamSlice,
    StaticFissionDropper,
    align_up,
    build_layer_pack_plans,
    drop_partition_weights,
)
from .pin_registry import PinRegistry
from .tripool import (
    NumaMemfdMirror,
    SimulatedTriPoolBackend,
    TriPoolVMM,
    UnifiedVmmStats,
    VmmOutOfMemoryError,
    resolve_vmm_so,
)
from .vae_scope import (
    VaeScopeCoordinator,
    VaeScopeGate,
    VaeScopePolicy,
    VaeShapeInfo,
)

__all__ = [
    "ALIGN_BYTES",
    "AllocatorScopeCollisionError",
    "AllocatorScopeController",
    "BudgetPlanSpec",
    "CudaGpuDeviceProbe",
    "DEFAULT_MAX_KV_TOKENS",
    "EvictableStoreAdapter",
    "ExpertPartitionSpec",
    "FakeGpuDeviceProbe",
    "GpuDeviceProbe",
    "HbmBudgetCoordinator",
    "HbmMemoryPlan",
    "LayerExpertPager",
    "LayerPackPlan",
    "NaiveHostOffloader",
    "NumaMemfdMirror",
    "ParamFilterSpec",
    "ParamSlice",
    "PinRegistry",
    "RuntimeBudgetPlanResult",
    "SimulatedTriPoolBackend",
    "StaticFissionDropper",
    "TriPoolVMM",
    "UnifiedVmmStats",
    "VaeScopeCoordinator",
    "VaeScopeGate",
    "VaeScopePolicy",
    "VaeShapeInfo",
    "VmmNaiveCache",
    "VmmOutOfMemoryError",
    "align_up",
    "build_layer_pack_plans",
    "compute_vmm_available_kv_bytes",
    "drop_partition_weights",
    "is_oom_exception",
    "is_vmm_oom_exception",
    "plan_runtime_memory_budget",
    "resolve_vmm_so",
]
