"""Canonical Layer-4 OOM exception classifiers (strictly zero upward imports)."""

from __future__ import annotations

from morphserve._core import VmmOutOfMemoryError


def is_vmm_oom_exception(exc: BaseException) -> bool:
    """Return True iff `exc` indicates TriPool-VMM physical pool exhaustion."""
    if isinstance(exc, VmmOutOfMemoryError):
        return True
    low = str(exc).lower()
    return "out of vmm memory" in low


def is_oom_exception(exc: BaseException) -> bool:
    """Classify Python/VMM MemoryError, PyTorch CUDA OutOfMemoryError, and allocator OOM messages."""
    if isinstance(exc, (MemoryError, VmmOutOfMemoryError)) or type(exc).__name__ == "OutOfMemoryError":
        return True
    low = str(exc).lower()
    return (
        "out of memory" in low
        or "out of vmm memory" in low
        or "cudaerrormemoryallocation" in low
        or "cuda_error_out_of_memory" in low
        or "cublas_status_alloc_failed" in low
        or "cudnn_status_alloc_failed" in low
        or ("torch_call_dispatcher" in low and "aten::new_empty" in low)
    )


__all__ = [
    "is_oom_exception",
    "is_vmm_oom_exception",
]
