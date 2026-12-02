"""MorphServe unified CPTGModelAdapter implementations (`BAGEL-7B-MoT`, `InternVL-U`, `Synthetic`)."""

from .bagel_adapter import BagelCPTGAdapter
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
    apply_vllm_omni_mm_limit,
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
from .internvl_u_adapter import (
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

__all__ = [
    "BagelCPTGAdapter",
    "BagelSessionContext",
    "CPTGModelAdapter",
    "GpuCPTGAdapterMixin",
    "InternVLUCPTGAdapter",
    "NeedsMainThreadRecomputeError",
    "PackedTransferState",
    "PendingDitDeferral",
    "SpeculativeLoopbackCache",
    "SyntheticCPTGAdapter",
    "SyntheticOutOfMemoryError",
    "apply_vllm_omni_mm_limit",
    "bagel_ctx_nbytes",
    "build_bagel_expert_partition",
    "build_internvlu_decoder_partition",
    "build_internvlu_vlm_partition",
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
    "unpack_bagel_kv_context",
    "unpack_bagel_multi_context",
    "unpack_internvlu_bridge_state",
]
