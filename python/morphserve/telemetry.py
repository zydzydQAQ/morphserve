"""Zero-dependency runtime telemetry utilities and NVML GPU poller shared across layers."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import threading
import time
from typing import Any, Sequence

MIB = 1024**2


def percentile(vals: Sequence[float], p: float) -> float:
    """Deterministic linear-interpolated percentile (zero external dependencies)."""
    if not vals:
        return 0.0
    s = sorted(float(x) for x in vals)
    idx = (len(s) - 1) * (float(p) / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, int(math.ceil(idx)))
    if lo == hi:
        return round(s[lo], 2)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 2)


def read_shmem_kib() -> int:
    """Read host `/proc/meminfo` `Shmem:` footprint in KiB."""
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
    """Lightweight background NVML poller tracking true peak HBM (`MiB`), SM/mem utilization, and per-PID audit."""

    def __init__(
        self,
        device: Any,
        rank: int = 0,
        interval_s: float = 0.075,
        *,
        allow_nvidia_smi_subprocess: bool | None = None,
    ) -> None:
        self.device = device
        self.rank = int(rank)
        self.interval_s = max(0.025, float(interval_s))
        if allow_nvidia_smi_subprocess is None:
            self._allow_nvidia_smi_subprocess = (
                os.environ.get("MORPHSERVE_ALLOW_NVIDIA_SMI_SUBPROC", "").strip().lower() in ("1", "true", "yes")
            )
        else:
            self._allow_nvidia_smi_subprocess = bool(allow_nvidia_smi_subprocess)
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._backend = "none"
        self._pynvml: Any = None
        self._nvml_lib: Any = None
        self._nvml_handle: Any = None
        self._nvml_initialized = False
        self._selector_kind = "index"
        self._selector_value: int | str = 0
        self._peak_used_mib = 0.0
        self._peak_compute_apps: list[dict[str, int | float]] = []
        self._last_apps_query_s = 0.0
        self._sums = [0.0, 0.0, 0.0]  # sm, mem, hbm
        self._cnts = [0, 0, 0]
        self._init_backend()

    def _resolve_device_selector(self) -> tuple[str, int | str]:
        dev_idx: int | None = None
        if isinstance(self.device, int) and not isinstance(self.device, bool):
            dev_idx = int(self.device)
        elif isinstance(self.device, str):
            raw_dev = self.device.strip()
            if ":" in raw_dev:
                try:
                    dev_idx = int(raw_dev.rsplit(":", 1)[-1])
                except ValueError:
                    dev_idx = None
            elif raw_dev.isdigit():
                dev_idx = int(raw_dev)
        elif isinstance(getattr(self.device, "index", None), int):
            dev_idx = int(self.device.index)
        logical_idx = int(dev_idx) if dev_idx is not None else int(self.rank)
        raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if raw_vis:
            entries = [tok.strip() for tok in raw_vis.split(",") if tok.strip()]
            entry = (
                entries[logical_idx]
                if 0 <= logical_idx < len(entries)
                else (entries[0] if len(entries) == 1 and dev_idx is None else None)
            )
            if entry is not None:
                if entry.startswith(("GPU-", "MIG-")):
                    return ("uuid", entry)
                try:
                    return ("index", int(entry))
                except ValueError:
                    pass
        return ("index", max(0, logical_idx))

    def _init_backend(self) -> None:
        kind, selector = self._resolve_device_selector()
        self._selector_kind, self._selector_value = str(kind), selector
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
                    fn = getattr(
                        lib,
                        "nvmlDeviceGetHandleByIndex_v2",
                        getattr(lib, "nvmlDeviceGetHandleByIndex", None),
                    )
                    if fn is not None:
                        fn.argtypes, fn.restype = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int
                        rc = int(fn(ctypes.c_uint(int(selector)), ctypes.byref(handle)))
                if rc == 0 and handle.value:
                    lib.nvmlDeviceGetMemoryInfo.argtypes = [
                        ctypes.c_void_p,
                        ctypes.POINTER(_NvmlMemoryStruct),
                    ]
                    lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
                    util_fn = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
                    if util_fn is not None:
                        util_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilizationStruct)]
                        util_fn.restype = ctypes.c_int
                    self._nvml_lib, self._nvml_handle, self._backend = lib, handle, "ctypes_nvml"
                    self._nvml_initialized = True
                    return
                shutdown_fn = getattr(lib, "nvmlShutdown", None)
                if shutdown_fn is not None:
                    try:
                        shutdown_fn()
                    except Exception:
                        pass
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
            except Exception:
                pass
            try:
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
            except Exception:
                pass
            try:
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

    def query_compute_processes(self) -> list[dict[str, int | float]]:
        """Query per-PID compute contexts resident on this physical GPU (`[{pid, used_mib}, ...]`)."""
        apps: list[dict[str, int | float]] = []
        if self._backend == "pynvml" and self._pynvml is not None and self._nvml_handle is not None:
            try:
                for proc in self._pynvml.nvmlDeviceGetComputeRunningProcesses(self._nvml_handle) or ():
                    pid = int(getattr(proc, "pid", 0) or 0)
                    raw_mem = getattr(proc, "usedGpuMemory", 0)
                    used = (
                        round(float(raw_mem) / MIB, 2)
                        if isinstance(raw_mem, (int, float)) and 0 < int(raw_mem) < (1 << 60)
                        else 0.0
                    )
                    if pid > 0:
                        apps.append({"pid": pid, "used_mib": used})
                apps.sort(key=lambda x: (-float(x["used_mib"]), int(x["pid"])))
                return apps
            except Exception:
                apps = []
        if not getattr(self, "_allow_nvidia_smi_subprocess", False):
            return apps
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self._selector_value}",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            )
            for line in out.splitlines():
                parts = [tok.strip() for tok in line.split(",")]
                if len(parts) >= 2:
                    try:
                        pid = int(parts[0])
                    except ValueError:
                        continue
                    try:
                        used = round(float(parts[1]), 2)
                    except ValueError:
                        used = 0.0
                    if pid > 0:
                        apps.append({"pid": pid, "used_mib": used})
            apps.sort(key=lambda x: (-float(x["used_mib"]), int(x["pid"])))
        except Exception:
            pass
        return apps

    def sample_once(self) -> float:
        used_mib, sm_pct, mem_pct, hbm_pct = self._query_raw()
        should_query_apps = False
        now_s = time.monotonic()
        with self._lock:
            new_peak = False
            if used_mib > self._peak_used_mib:
                self._peak_used_mib, new_peak = used_mib, True
            for i, val in enumerate((sm_pct, mem_pct, hbm_pct)):
                if val is not None:
                    self._sums[i] += val
                    self._cnts[i] += 1
            if new_peak and used_mib > 0.0:
                if self._backend == "pynvml" or (now_s - self._last_apps_query_s) >= 2.0:
                    self._last_apps_query_s = now_s
                    should_query_apps = True
        if should_query_apps:
            apps = self.query_compute_processes()
            if apps:
                with self._lock:
                    self._peak_compute_apps = apps
        return used_mib

    def reset(self) -> float:
        used_mib, _, _, _ = self._query_raw()
        apps = self.query_compute_processes() if used_mib > 0.0 else []
        with self._lock:
            self._peak_used_mib = used_mib
            self._peak_compute_apps = list(apps)
            self._sums, self._cnts = [0.0, 0.0, 0.0], [0, 0, 0]
        return used_mib

    def compute_apps_summary(self, *, worker_pid: int | None = None) -> dict[str, Any]:
        """Return compact per-PID compute-app audit on this physical GPU (highlighting any stray PIDs)."""
        cur_apps = self.query_compute_processes()
        with self._lock:
            peak_apps = list(self._peak_compute_apps)

        def _key(seq: list[dict[str, int | float]]) -> tuple[int, float]:
            return (len(seq), sum(float(p.get("used_mib", 0.0)) for p in seq))

        apps = sorted(
            peak_apps if (peak_apps and _key(peak_apps) >= _key(cur_apps)) else cur_apps,
            key=lambda x: (-float(x.get("used_mib", 0.0)), int(x.get("pid", 0))),
        )
        my_pid = int(os.getpid() if worker_pid is None else worker_pid)
        if not apps:
            stray, match_mode = [], "empty"
        elif any(int(p.get("pid", 0)) == my_pid for p in apps):
            stray, match_mode = [p for p in apps if int(p.get("pid", 0)) != my_pid], "exact_pid"
        else:
            # PID-namespaced containers: attribute largest resident context to this worker, rest as stray.
            stray, match_mode = apps[1:], "container_ns_fallback"
        return {
            "worker_pid": my_pid,
            "nvml_device_selector": str(self._selector_value),
            "nvml_pid_match_mode": match_mode,
            "nvml_compute_apps": apps,
            "nvml_compute_app_count": int(len(apps)),
            "nvml_stray_pid_count": int(len(stray)),
            "nvml_stray_used_mib": round(sum(float(p.get("used_mib", 0.0)) for p in stray), 2),
        }

    def snapshot(self) -> tuple[float, float, int]:
        ext = self.snapshot_extended()
        return float(ext["peak_used_mib"]), float(ext["sm_util_mean_pct"]), int(ext["sm_util_samples"])

    def snapshot_extended(self) -> dict[str, float | int]:
        with self._lock:
            means = [self._sums[i] / float(self._cnts[i]) if self._cnts[i] > 0 else 0.0 for i in range(3)]
            return {
                "peak_used_mib": float(self._peak_used_mib),
                "sm_util_mean_pct": float(means[0]),
                "sm_util_samples": int(self._cnts[0]),
                "mem_util_mean_pct": float(means[1]),
                "mem_util_samples": int(self._cnts[1]),
                "hbm_util_mean_pct": float(means[2]),
                "hbm_util_samples": int(self._cnts[2]),
            }

    def _run_loop(self) -> None:
        while not self._stop_ev.wait(self.interval_s):
            self.sample_once()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self._backend == "none":
            self._init_backend()
        self._stop_ev.clear()
        self.sample_once()
        self._thread = threading.Thread(target=self._run_loop, name=f"ms-nvml-poller-r{self.rank}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        thr, self._thread = self._thread, None
        if thr is not None and thr.is_alive():
            thr.join(timeout=1.0)
        if getattr(self, "_nvml_initialized", False):
            self._nvml_initialized = False
            backend = getattr(self, "_backend", "none")
            self._nvml_handle = None
            self._backend = "none"
            if backend == "pynvml" and self._pynvml is not None:
                try:
                    self._pynvml.nvmlShutdown()
                except Exception:
                    pass
                self._pynvml = None
            elif backend == "ctypes_nvml" and self._nvml_lib is not None:
                shutdown_fn = getattr(self._nvml_lib, "nvmlShutdown", None)
                if shutdown_fn is not None:
                    try:
                        shutdown_fn()
                    except Exception:
                        pass
                self._nvml_lib = None


_GpuNvmlPoller = GpuNvmlPoller

__all__ = [
    "GpuNvmlPoller",
    "MIB",
    "_GpuNvmlPoller",
    "_NvmlMemoryStruct",
    "_NvmlUtilizationStruct",
    "gpu_mem_info_mib",
    "percentile",
    "read_shmem_kib",
]
