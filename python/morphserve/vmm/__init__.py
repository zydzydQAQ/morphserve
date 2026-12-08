"""MorphServe Module 1: TriPool-VMM Python bindings, HbmBudgetCoordinator, VmmNaiveCache, and LayerExpertPager."""

from .budget_coordinator import (
    AllocatorScopeCollisionError,
    AllocatorScopeController,
    BudgetPlanSpec,
    EvictableStoreAdapter,
    HbmBudgetCoordinator,
    HbmMemoryPlan,
    VaeScopeGate,
    VaeScopePolicy,
    VaeShapeInfo,
)
from .device_probe import (
    CudaGpuDeviceProbe,
    FakeGpuDeviceProbe,
    GpuDeviceProbe,
)
from .kv_cache import DEFAULT_MAX_KV_TOKENS, VmmNaiveCache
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
from .tripool import (
    NumaMemfdMirror,
    SimulatedTriPoolBackend,
    TriPoolVMM,
    UnifiedVmmStats,
    VmmOutOfMemoryError,
    resolve_vmm_so,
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
    "SimulatedTriPoolBackend",
    "StaticFissionDropper",
    "TriPoolVMM",
    "UnifiedVmmStats",
    "VaeScopeGate",
    "VaeScopePolicy",
    "VaeShapeInfo",
    "VmmNaiveCache",
    "VmmOutOfMemoryError",
    "align_up",
    "build_layer_pack_plans",
    "drop_partition_weights",
    "resolve_vmm_so",
]
