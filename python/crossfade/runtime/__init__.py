"""Crossfade Python Data-Plane Runtime: TriPool-VMM wrappers, HBM budget, preemption, and ModelWorker."""

from __future__ import annotations

from .memory import HbmBudgetManager, ModelMemoryProfile, VaeScopePolicy
from .preempt import SEG_ATTN, SEG_LAYER, SEG_MLP, ArDecodeTask, PreemptionController
from .vmm import (
    ExpertPager,
    ExpertPartitionSpec,
    H2dLock,
    LayerPackPlan,
    NumaMirror,
    ParamSlice,
    PeerTransport,
    TriPoolVmm,
    VmmKvCache,
    build_layer_pack_plans,
)
from .worker import ModelWorker

__all__ = [
    "ArDecodeTask",
    "ExpertPager",
    "ExpertPartitionSpec",
    "H2dLock",
    "HbmBudgetManager",
    "LayerPackPlan",
    "ModelMemoryProfile",
    "ModelWorker",
    "NumaMirror",
    "ParamSlice",
    "PeerTransport",
    "PreemptionController",
    "SEG_ATTN",
    "SEG_LAYER",
    "SEG_MLP",
    "TriPoolVmm",
    "VaeScopePolicy",
    "VmmKvCache",
    "build_layer_pack_plans",
]
