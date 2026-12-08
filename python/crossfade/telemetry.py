"""Shared zero-dependency telemetry utilities, canonical OOM predicate, and NVML GPU poller."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import math
import os
import threading
import time
from typing import Any

from ._ffi import VmmOutOfMemoryError

MIB = 1024**2


def percentile(vals: Sequence[float], pct: float) -> float:
    """Deterministic linear-interpolated percentile rounded to 2 decimals."""
    if not vals:
        return 0.0
    ordered = sorted(float(x) for x in vals)
    idx = (len(ordered) - 1) * (max(0.0, min(100.0, float(pct))) / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(ordered) - 1, int(math.ceil(idx)))
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def is_oom_exception(exc: BaseException) -> bool:
    """Single canonical OOM classifier shared by runtime, worker, and eval runners."""
    if isinstance(exc, (VmmOutOfMemoryError, MemoryError)):
        return True
    if type(exc).__name__ in ("OutOfMemoryError", "VmmOutOfMemoryError"):
        return True
    low = str(exc).lower()
    return (
        "out of memory" in low
        or "cudaerrormemoryallocation" in low
        or "cublas_status_alloc_failed" in low
        or "cf_err_oom" in low
        or ("torch_call_dispatcher" in low and "aten::new_empty" in low)
    )


def read_shmem_kib() -> int:
    """Read host `/proc/meminfo` `Shmem:` footprint in KiB (returns 0 off Linux)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Shmem:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def gpu_mem_info_mib(device: int = 0) -> dict[str, float]:
    """Snapshot PyTorch allocator and CUDA driver HBM usage in MiB on `device`."""
    import torch

    free_b, total_b = torch.cuda.mem_get_info(device)
    return {
        "torch_alloc_mib": round(torch.cuda.memory_allocated(device) / MIB, 2),
        "torch_reserved_mib": round(torch.cuda.memory_reserved(device) / MIB, 2),
        "driver_used_mib": round((total_b - free_b) / MIB, 2),
        "driver_free_mib": round(free_b / MIB, 2),
    }


class _NvmlMemoryStruct(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilizationStruct(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class GpuNvmlPoller:
    """Background NVML poller tracking peak physical HBM (`MiB`) and SM/memory utilization."""

    def __init__(self, device: Any, rank: int = 0, interval_s: float = 0.075) -> None:
        self.device = device
        self.rank = int(rank)
        self.interval_s = max(0.025, float(interval_s))
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._backend = "none"
        self._pynvml: Any = None
        self._nvml_lib: Any = None
        self._nvml_handle: Any = None
        self._nvml_initialized = False
        self._peak_used_mib = 0.0
        self._sums = [0.0, 0.0, 0.0]  # sm, mem, hbm
        self._cnts = [0, 0, 0]
        self._init_backend()

    def _resolve_device_selector(self) -> tuple[str, int | str]:
        dev_idx: int | None = None
        if isinstance(self.device, int) and not isinstance(self.device, bool):
            dev_idx = int(self.device)
        elif isinstance(self.device, str):
            raw = self.device.strip()
            if ":" in raw and raw.rsplit(":", 1)[-1].isdigit():
                dev_idx = int(raw.rsplit(":", 1)[-1])
            elif raw.isdigit():
                dev_idx = int(raw)
        elif isinstance(getattr(self.device, "index", None), int):
            dev_idx = int(self.device.index)
        logical_idx = int(dev_idx) if dev_idx is not None else int(self.rank)
        raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if raw_vis:
            entries = [tok.strip() for tok in raw_vis.split(",") if tok.strip()]
            entry = entries[logical_idx] if 0 <= logical_idx < len(entries) else (
                entries[0] if len(entries) == 1 and dev_idx is None else None
            )
            if entry is not None:
                if entry.startswith(("GPU-", "MIG-")):
                    return ("uuid", entry)
                if entry.isdigit():
                    return ("index", int(entry))
        return ("index", max(0, logical_idx))

    def _init_backend(self) -> None:
        kind, selector = self._resolve_device_selector()
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml_handle = (
                pynvml.nvmlDeviceGetHandleByUUID(str(selector).encode("utf-8"))
                if kind == "uuid"
                else pynvml.nvmlDeviceGetHandleByIndex(int(selector))
            )
            self._pynvml = pynvml
            self._nvml_initialized = True
            self._backend = "pynvml"
            return
        except Exception:
            pass
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            init_fn = getattr(lib, "nvmlInit_v2", getattr(lib, "nvmlInit", None))
            if init_fn is not None and int(init_fn()) == 0:
                handle, rc = ctypes.c_void_p(), -1
                if kind == "uuid":
                    fn = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
                    if fn is not None:
                        fn.argtypes, fn.restype = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int
                        rc = int(fn(str(selector).encode("utf-8"), ctypes.byref(handle)))
                else:
                    fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", getattr(lib, "nvmlDeviceGetHandleByIndex", None))
                    if fn is not None:
                        fn.argtypes, fn.restype = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int
                        rc = int(fn(ctypes.c_uint(int(selector)), ctypes.byref(handle)))
                if rc == 0 and handle.value:
                    lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryStruct)]
                    lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
                    ufn = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
                    if ufn is not None:
                        ufn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilizationStruct)]
                        ufn.restype = ctypes.c_int
                    self._nvml_lib, self._nvml_handle, self._backend = lib, handle, "ctypes_nvml"
                    self._nvml_initialized = True
                    return
                if (shutdown_fn := getattr(lib, "nvmlShutdown", None)) is not None:
                    shutdown_fn()
        except Exception:
            pass
        self._backend = "cuda_mem_info"

    def _query_raw(self) -> tuple[float, float | None, float | None, float | None]:
        used_mib, sm_pct, mem_pct, hbm_pct = 0.0, None, None, None
        if self._backend == "pynvml" and self._pynvml is not None and self._nvml_handle is not None:
            try:
                mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                used_mib = float(mem.used) / MIB
                hbm_pct = 100.0 * float(mem.used) / float(mem.total) if float(mem.total) > 0.0 else None
                util = self._pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                sm_pct, mem_pct = float(util.gpu), float(util.memory)
            except Exception:
                pass
            return used_mib, sm_pct, mem_pct, hbm_pct
        if self._backend == "ctypes_nvml" and self._nvml_lib is not None and self._nvml_handle is not None:
            try:
                ms = _NvmlMemoryStruct()
                if int(self._nvml_lib.nvmlDeviceGetMemoryInfo(self._nvml_handle, ctypes.byref(ms))) == 0:
                    used_mib = float(ms.used) / MIB
                    hbm_pct = 100.0 * float(ms.used) / float(ms.total) if float(ms.total) > 0.0 else None
                ufn = getattr(self._nvml_lib, "nvmlDeviceGetUtilizationRates", None)
                us = _NvmlUtilizationStruct()
                if ufn is not None and int(ufn(self._nvml_handle, ctypes.byref(us))) == 0:
                    sm_pct, mem_pct = float(us.gpu), float(us.memory)
            except Exception:
                pass
            return used_mib, sm_pct, mem_pct, hbm_pct
        try:
            import torch

            if torch.cuda.is_available() and getattr(self.device, "type", "cuda") == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(self.device)
                if int(total_b) > 0:
                    used_b = float(int(total_b) - int(free_b))
                    return used_b / MIB, None, None, 100.0 * used_b / float(int(total_b))
        except Exception:
            pass
        return 0.0, None, None, None

    def sample_once(self) -> float:
        used_mib, sm_pct, mem_pct, hbm_pct = self._query_raw()
        with self._lock:
            if used_mib > self._peak_used_mib:
                self._peak_used_mib = used_mib
            for idx, val in enumerate((sm_pct, mem_pct, hbm_pct)):
                if val is not None:
                    self._sums[idx] += val
                    self._cnts[idx] += 1
        return used_mib

    def reset(self) -> float:
        used_mib, _, _, _ = self._query_raw()
        with self._lock:
            self._peak_used_mib = used_mib
            self._sums = [0.0, 0.0, 0.0]
            self._cnts = [0, 0, 0]
        return used_mib

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            means = [self._sums[i] / float(self._cnts[i]) if self._cnts[i] > 0 else 0.0 for i in range(3)]
            return {
                "peak_used_mib": round(float(self._peak_used_mib), 2),
                "sm_util_mean_pct": round(float(means[0]), 2),
                "sm_util_samples": int(self._cnts[0]),
                "mem_util_mean_pct": round(float(means[1]), 2),
                "hbm_util_mean_pct": round(float(means[2]), 2),
            }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self._backend == "none":
            self._init_backend()
        self._stop_ev.clear()
        self.sample_once()
        self._thread = threading.Thread(
            target=lambda: [self.sample_once() for _ in iter(lambda: self._stop_ev.wait(self.interval_s), True)],
            name=f"cf-nvml-r{self.rank}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        thr, self._thread = self._thread, None
        if thr is not None and thr.is_alive():
            thr.join(timeout=1.0)
        if self._nvml_initialized:
            self._nvml_initialized = False
            if self._backend == "pynvml" and self._pynvml is not None:
                try:
                    self._pynvml.nvmlShutdown()
                except Exception:
                    pass
            elif self._backend == "ctypes_nvml" and self._nvml_lib is not None:
                if (shutdown_fn := getattr(self._nvml_lib, "nvmlShutdown", None)) is not None:
                    try:
                        shutdown_fn()
                    except Exception:
                        pass
            self._pynvml = self._nvml_lib = self._nvml_handle = None
            self._backend = "none"
