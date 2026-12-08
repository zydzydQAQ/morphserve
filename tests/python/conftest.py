"""Shared Google-style test fixtures and fakes for Crossfade interface tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any

import pytest

# Ensure `python/` and repo root (`eval/`) are importable without editable install.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT / "python"), str(_REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)


class FakeClock:
    """Deterministic monotonic clock for scheduler, preemption, and think-time tests."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._now_s = float(start_s)

    def now_s(self) -> float:
        return self._now_s

    def now_ms(self) -> float:
        return self._now_s * 1000.0

    def advance_s(self, delta_s: float) -> float:
        self._now_s += max(0.0, float(delta_s))
        return self._now_s

    def advance_ms(self, delta_ms: float) -> float:
        return self.advance_s(float(delta_ms) / 1000.0)


@dataclass
class FakeGpuDeviceProbe:
    """In-memory GPU device probe for CPU-only HBM budget and worker tests."""

    device_index: int = 0
    is_cuda: bool = False
    total_bytes: int = 40 * (1024**3)
    allocated_bytes: int = 0
    reserved_bytes: int = 0
    peak_reserved_bytes: int = 0
    memory_fraction: float = 1.0
    empty_cache_calls: int = 0
    sync_calls: int = 0

    @property
    def device(self) -> str:
        return f"cuda:{self.device_index}" if self.is_cuda else "cpu"

    def mem_get_info(self) -> tuple[int, int]:
        free_b = max(0, self.total_bytes - self.reserved_bytes)
        return free_b, self.total_bytes

    def memory_allocated(self) -> int:
        return self.allocated_bytes

    def memory_reserved(self) -> int:
        return self.reserved_bytes

    def max_memory_reserved(self) -> int:
        return max(self.peak_reserved_bytes, self.reserved_bytes)

    def unused_reserved_bytes(self) -> int:
        return max(0, self.reserved_bytes - self.allocated_bytes)

    def set_memory_fraction(self, fraction: float) -> None:
        self.memory_fraction = float(fraction)

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1
        self.reserved_bytes = self.allocated_bytes

    def reset_peak_memory_stats(self) -> None:
        self.peak_reserved_bytes = self.reserved_bytes

    def synchronize_device(self) -> None:
        self.sync_calls += 1


@dataclass
class FakeVmm:
    """Lightweight behavioral fake for unit-testing Python memory/worker seams."""

    total_bytes: int = 16 * (1024**3)
    free_bytes: int = 12 * (1024**3)
    kv_free_bytes_val: int = 8 * (1024**3)
    swapped_sessions: set[int] = field(default_factory=set)
    pinned_sessions: set[int] = field(default_factory=set)
    expert_resident: dict[int, set[int]] = field(default_factory=dict)
    scope_depth: int = 0
    next_session_id: int = 1
    next_region_id: int = 1

    def quick_pool_bytes(self) -> tuple[int, int, int]:
        return self.total_bytes, self.free_bytes, self.kv_free_bytes_val

    def kv_free_bytes(self, for_dit: bool = False, extra_driver_free_bytes: int = 0) -> int:
        _ = for_dit
        return self.kv_free_bytes_val + int(extra_driver_free_bytes)

    def scope_begin(self) -> None:
        self.scope_depth += 1

    def scope_end(self, stream_ptr: int = 0) -> int:
        _ = stream_ptr
        self.scope_depth = max(0, self.scope_depth - 1)
        return 0

    def kv_session_create(self) -> int:
        sid = self.next_session_id
        self.next_session_id += 1
        return sid

    def kv_session_destroy(self, session_id: int) -> None:
        self.swapped_sessions.discard(session_id)
        self.pinned_sessions.discard(session_id)

    def kv_session_set_pinned(self, session_id: int, pinned: bool) -> None:
        if pinned:
            self.pinned_sessions.add(session_id)
        else:
            self.pinned_sessions.discard(session_id)

    def kv_session_any_swapped(self, session_id: int) -> bool:
        return session_id in self.swapped_sessions

    def expert_resident_count(self, expert_id: int) -> int:
        return len(self.expert_resident.get(expert_id, set()))

    def stats_dict(self) -> dict[str, Any]:
        return {
            "pool_total_bytes": self.total_bytes,
            "pool_free_bytes": self.free_bytes,
            "kv_free_bytes": self.kv_free_bytes_val,
            "kv_swapped_pages": len(self.swapped_sessions),
            "expert_resident_layers": sum(len(s) for s in self.expert_resident.values()),
        }


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock(start_s=100.0)


@pytest.fixture
def fake_probe() -> FakeGpuDeviceProbe:
    return FakeGpuDeviceProbe()


@pytest.fixture
def fake_vmm() -> FakeVmm:
    return FakeVmm()
