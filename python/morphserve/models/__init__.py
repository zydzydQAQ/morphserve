"""MorphServe unified CPTGModelAdapter implementations (`BAGEL-7B-MoT`, `InternVL-U`, `Synthetic`)."""

from .backend_seam import (
    BackendManifest,
    ModelBackendAdapter,
    RuntimeMemoryHooks,
    SessionSlot,
    StreamTransferBackend,
    SyntheticModelAdapter,
    TransferViewLease,
)
from .bagel_adapter import BagelArTurnAdmitter, BagelCPTGAdapter, VllmOmniBagelAdapter
from .bagel_context import (
    BagelSessionContext,
    PendingDitDeferral,
    SpeculativeLoopbackCache,
    bagel_ctx_nbytes,
    collect_bagel_stream_views,
    finalize_bagel_stream_recv,
    pack_bagel_kv_context,
    pack_bagel_multi_context,
    prealloc_bagel_stream_recv,
    unpack_bagel_kv_context,
    unpack_bagel_multi_context,
)
from .bagel_loader import (
    build_bagel_expert_partition,
    load_bagel_pipeline,
)
from .base import (
    CPTGModelAdapter,
    GpuCPTGAdapterMixin,
    NeedsMainThreadRecomputeError,
    PackedTransferState,
    SyntheticCPTGAdapter,
    SyntheticOutOfMemoryError,
    compute_vmm_available_kv_bytes,
    copy_chunk_to_views,
    copy_views_to_chunk,
    is_oom_exception,
)
from .device_probe import (
    CudaGpuDeviceProbe,
    FakeGpuDeviceProbe,
    GpuDeviceProbe,
)
from .internvl_u_adapter import (
    InternVLUAdapter,
    InternVLUCPTGAdapter,
    compute_internvlu_memory_plan,
    pack_internvlu_bridge_state,
    unpack_internvlu_bridge_state,
)
from .internvl_u_loader import (
    build_internvlu_decoder_partition,
    build_internvlu_vlm_partition,
    load_internvlu_pipeline,
)
from .registry import (
    DEFAULT_MODEL_REGISTRY,
    ModelBackendRegistry,
    ModelBuildRequest,
    build_worker_adapter,
    resolve_use_unified_runtime,
)
from .runtime import UnifiedModelRuntime

__all__ = [
    "BackendManifest",
    "BagelArTurnAdmitter",
    "BagelCPTGAdapter",
    "BagelSessionContext",
    "CPTGModelAdapter",
    "CudaGpuDeviceProbe",
    "DEFAULT_MODEL_REGISTRY",
    "FakeGpuDeviceProbe",
    "GpuCPTGAdapterMixin",
    "GpuDeviceProbe",
    "InternVLUAdapter",
    "InternVLUCPTGAdapter",
    "ModelBackendAdapter",
    "ModelBackendRegistry",
    "ModelBuildRequest",
    "NeedsMainThreadRecomputeError",
    "PackedTransferState",
    "PendingDitDeferral",
    "RuntimeMemoryHooks",
    "SessionSlot",
    "SpeculativeLoopbackCache",
    "StreamTransferBackend",
    "SyntheticCPTGAdapter",
    "SyntheticModelAdapter",
    "SyntheticOutOfMemoryError",
    "TransferViewLease",
    "UnifiedModelRuntime",
    "VllmOmniBagelAdapter",
    "bagel_ctx_nbytes",
    "build_bagel_expert_partition",
    "build_internvlu_decoder_partition",
    "build_internvlu_vlm_partition",
    "build_worker_adapter",
    "collect_bagel_stream_views",
    "compute_internvlu_memory_plan",
    "compute_vmm_available_kv_bytes",
    "copy_chunk_to_views",
    "copy_views_to_chunk",
    "finalize_bagel_stream_recv",
    "is_oom_exception",
    "load_bagel_pipeline",
    "load_internvlu_pipeline",
    "pack_bagel_kv_context",
    "pack_bagel_multi_context",
    "pack_internvlu_bridge_state",
    "prealloc_bagel_stream_recv",
    "resolve_use_unified_runtime",
    "unpack_bagel_kv_context",
    "unpack_bagel_multi_context",
    "unpack_internvlu_bridge_state",
]
