"""Backward-compatible Layer-3 re-export of Layer-4 `morphserve.vmm.device_probe`."""

from __future__ import annotations

from morphserve.vmm.device_probe import (
    MIB,
    CudaGpuDeviceProbe,
    FakeGpuDeviceProbe,
    GpuDeviceProbe,
    _parse_device_index,
)

__all__ = [
    "CudaGpuDeviceProbe",
    "FakeGpuDeviceProbe",
    "GpuDeviceProbe",
    "MIB",
    "_parse_device_index",
]
