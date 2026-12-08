"""Injectable Layer-4 `GpuDeviceProbe` abstraction separating CUDA telemetry/control from VMM and model runtime logic."""

from __future__ import annotations

import threading
from typing import Any, Protocol, runtime_checkable

MIB = 1024**2


@runtime_checkable
class GpuDeviceProbe(Protocol):
    """Minimal device memory & stream probe enabling deterministic CPU TDD without `torch.cuda` monkeypatching."""

    @property
    def is_cuda(self) -> bool: ...

    @property
    def device(self) -> Any: ...

    @property
    def device_index(self) -> int: ...

    def set_device(self) -> None: ...

    def mem_get_info(self) -> tuple[int, int]: ...

    def memory_allocated(self) -> int: ...

    def memory_reserved(self) -> int: ...

    def unused_reserved_bytes(self) -> int: ...

    def max_memory_reserved(self) -> int: ...

    def set_memory_fraction(self, fraction: float) -> None: ...

    def empty_cache(self) -> None: ...

    def reset_peak_memory_stats(self) -> None: ...

    def synchronize_device(self) -> None: ...

    def synchronize_current_stream(self) -> None: ...

    def current_stream_ptr(self) -> int: ...


def _parse_device_index(device: Any, default_index: int = 0) -> int:
    idx = getattr(device, "index", None)
    if isinstance(idx, int):
        return int(idx)
    if isinstance(device, str) and ":" in device:
        try:
            return int(device.strip().rsplit(":", 1)[-1])
        except ValueError:
            pass
    return int(default_index)


class CudaGpuDeviceProbe:
    """Real PyTorch CUDA `GpuDeviceProbe` that cleanly no-ops on CPU devices or CUDA-less hosts."""

    def __init__(
        self,
        device: Any | None = None,
        *,
        device_index: int = 0,
        torch_getter: Any | None = None,
        assume_cuda: bool = False,
    ) -> None:
        self._device_index = int(device_index)
        self._torch_getter = torch_getter
        self._assume_cuda = bool(assume_cuda)
        if device is None:
            try:
                import torch

                self._device: Any = torch.device(f"cuda:{self._device_index}")
            except ImportError:
                self._device = f"cuda:{self._device_index}"
        elif isinstance(device, str):
            try:
                import torch

                self._device = torch.device(device)
            except ImportError:
                self._device = device
        else:
            self._device = device
        self._device_index = _parse_device_index(self._device, default_index=self._device_index)

    def _get_torch(self) -> Any | None:
        if callable(self._torch_getter):
            return self._torch_getter()
        try:
            import torch

            return torch
        except ImportError:
            return None

    @property
    def is_cuda(self) -> bool:
        t = self._get_torch()
        if t is None:
            return False
        if self._assume_cuda:
            return True
        if isinstance(self._device, int):
            dev_type = "cuda"
        else:
            dev_type = getattr(self._device, "type", None)
            if dev_type is None:
                dev_type = str(self._device).split(":", 1)[0].strip().lower()
        if dev_type != "cuda":
            return False
        is_avail = getattr(t.cuda, "is_available", None)
        return bool(is_avail()) if callable(is_avail) else False

    @property
    def device(self) -> Any:
        return self._device

    @property
    def device_index(self) -> int:
        return self._device_index

    def set_device(self) -> None:
        if not self.is_cuda:
            return
        t = self._get_torch()
        if t is not None and callable(getattr(t.cuda, "set_device", None)):
            t.cuda.set_device(self._device)

    def mem_get_info(self) -> tuple[int, int]:
        if not self.is_cuda:
            return 0, 0
        t = self._get_torch()
        if t is None or not callable(getattr(t.cuda, "mem_get_info", None)):
            return 0, 0
        free_b, total_b = t.cuda.mem_get_info(self._device)
        return int(free_b), int(total_b)

    def memory_allocated(self) -> int:
        if not self.is_cuda:
            return 0
        t = self._get_torch()
        if t is None or not callable(getattr(t.cuda, "memory_allocated", None)):
            return 0
        return int(t.cuda.memory_allocated(self._device))

    def memory_reserved(self) -> int:
        if not self.is_cuda:
            return 0
        t = self._get_torch()
        if t is None or not callable(getattr(t.cuda, "memory_reserved", None)):
            return 0
        return int(t.cuda.memory_reserved(self._device))

    def unused_reserved_bytes(self) -> int:
        if not self.is_cuda:
            return 0
        return max(0, self.memory_reserved() - self.memory_allocated())

    def max_memory_reserved(self) -> int:
        if not self.is_cuda:
            return 0
        t = self._get_torch()
        if t is None or not callable(getattr(t.cuda, "max_memory_reserved", None)):
            return 0
        return int(t.cuda.max_memory_reserved(self._device))

    def set_memory_fraction(self, fraction: float) -> None:
        if not self.is_cuda:
            return
        t = self._get_torch()
        if t is not None and callable(getattr(t.cuda, "set_per_process_memory_fraction", None)):
            t.cuda.set_per_process_memory_fraction(float(fraction), self._device)

    def empty_cache(self) -> None:
        if not self.is_cuda:
            return
        t = self._get_torch()
        if t is not None and callable(getattr(t.cuda, "empty_cache", None)):
            t.cuda.empty_cache()

    def reset_peak_memory_stats(self) -> None:
        if not self.is_cuda:
            return
        t = self._get_torch()
        if t is not None and callable(getattr(t.cuda, "reset_peak_memory_stats", None)):
            t.cuda.reset_peak_memory_stats(self._device)

    def synchronize_device(self) -> None:
        if not self.is_cuda:
            return
        t = self._get_torch()
        if t is not None and callable(getattr(t.cuda, "synchronize", None)):
            t.cuda.synchronize(self._device)

    def synchronize_current_stream(self) -> None:
        if not self.is_cuda:
            return
        t = self._get_torch()
        if t is not None and callable(getattr(t.cuda, "current_stream", None)):
            t.cuda.current_stream(self._device).synchronize()

    def current_stream_ptr(self) -> int:
        if not self.is_cuda:
            return 0
        t = self._get_torch()
        if t is None or not callable(getattr(t.cuda, "current_stream", None)):
            return 0
        return int(t.cuda.current_stream(self._device).cuda_stream)


class FakeGpuDeviceProbe:
    """Deterministic in-memory `GpuDeviceProbe` for fast CPU TDD with zero `torch.cuda` monkeypatching."""

    def __init__(
        self,
        *,
        total_mib: float = 40_960.0,
        free_mib: float = 32_768.0,
        allocated_mib: float = 0.0,
        reserved_mib: float = 0.0,
        max_reserved_mib: float | None = None,
        is_cuda: bool = True,
        device: Any | None = None,
        device_index: int = 0,
        stream_ptr: int = 0,
        empty_cache_releases_unused: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._is_cuda = bool(is_cuda)
        self._device_index = int(device_index)
        if device is None:
            try:
                import torch

                self._device: Any = torch.device("cpu")
            except ImportError:
                self._device = "cpu"
        else:
            self._device = device
        self._total_bytes = max(0, int(round(float(total_mib) * MIB)))
        self._free_bytes = max(0, int(round(float(free_mib) * MIB)))
        self._allocated_bytes = max(0, int(round(float(allocated_mib) * MIB)))
        self._reserved_bytes = max(self._allocated_bytes, int(round(float(reserved_mib) * MIB)))
        init_max = self._reserved_bytes if max_reserved_mib is None else int(round(float(max_reserved_mib) * MIB))
        self._max_reserved_bytes = max(self._reserved_bytes, init_max)
        self._stream_ptr = int(stream_ptr)
        self._empty_cache_releases_unused = bool(empty_cache_releases_unused)

        self.memory_fractions_set: list[float] = []
        self.empty_cache_calls: int = 0
        self.sync_calls: int = 0
        self.peak_resets: int = 0

    @property
    def is_cuda(self) -> bool:
        with self._lock:
            return self._is_cuda

    @is_cuda.setter
    def is_cuda(self, value: bool) -> None:
        with self._lock:
            self._is_cuda = bool(value)

    @property
    def device(self) -> Any:
        with self._lock:
            return self._device

    @property
    def device_index(self) -> int:
        with self._lock:
            return self._device_index

    def set_memory_state(
        self,
        *,
        total_mib: float | None = None,
        free_mib: float | None = None,
        allocated_mib: float | None = None,
        reserved_mib: float | None = None,
        max_reserved_mib: float | None = None,
    ) -> None:
        with self._lock:
            if total_mib is not None:
                self._total_bytes = max(0, int(round(float(total_mib) * MIB)))
            if free_mib is not None:
                self._free_bytes = max(0, int(round(float(free_mib) * MIB)))
            if allocated_mib is not None:
                self._allocated_bytes = max(0, int(round(float(allocated_mib) * MIB)))
            if reserved_mib is not None:
                self._reserved_bytes = max(0, int(round(float(reserved_mib) * MIB)))
            if max_reserved_mib is not None:
                self._max_reserved_bytes = max(0, int(round(float(max_reserved_mib) * MIB)))
            else:
                self._max_reserved_bytes = max(self._max_reserved_bytes, self._reserved_bytes)

    def set_device(self) -> None:
        return None

    def mem_get_info(self) -> tuple[int, int]:
        with self._lock:
            if not self._is_cuda:
                return 0, 0
            return self._free_bytes, self._total_bytes

    def memory_allocated(self) -> int:
        with self._lock:
            return self._allocated_bytes if self._is_cuda else 0

    def memory_reserved(self) -> int:
        with self._lock:
            return self._reserved_bytes if self._is_cuda else 0

    def unused_reserved_bytes(self) -> int:
        with self._lock:
            if not self._is_cuda:
                return 0
            return max(0, self._reserved_bytes - self._allocated_bytes)

    def max_memory_reserved(self) -> int:
        with self._lock:
            if not self._is_cuda:
                return 0
            return max(self._max_reserved_bytes, self._reserved_bytes)

    def set_memory_fraction(self, fraction: float) -> None:
        with self._lock:
            self.memory_fractions_set.append(float(fraction))

    def empty_cache(self) -> None:
        with self._lock:
            self.empty_cache_calls += 1
            if self._is_cuda and self._empty_cache_releases_unused:
                unused = max(0, self._reserved_bytes - self._allocated_bytes)
                if unused > 0:
                    self._reserved_bytes = self._allocated_bytes
                    self._free_bytes = min(self._total_bytes, self._free_bytes + unused)

    def reset_peak_memory_stats(self) -> None:
        with self._lock:
            self.peak_resets += 1
            self._max_reserved_bytes = self._reserved_bytes

    def synchronize_device(self) -> None:
        with self._lock:
            self.sync_calls += 1

    def synchronize_current_stream(self) -> None:
        with self._lock:
            self.sync_calls += 1

    def current_stream_ptr(self) -> int:
        with self._lock:
            return self._stream_ptr if self._is_cuda else 0


__all__ = [
    "CudaGpuDeviceProbe",
    "FakeGpuDeviceProbe",
    "GpuDeviceProbe",
    "MIB",
    "_parse_device_index",
]
