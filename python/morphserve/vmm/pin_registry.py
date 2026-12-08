"""Single-owner Layer-4 `PinRegistry` for active & direct-swapped context pin ref-counts and epoch wakeups."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
import threading
import time
from types import MappingProxyType
from typing import Callable, Iterator


class PinRegistry:
    """Sole owner of `active_pins` and `direct_swapped_pins` ref-counts, lock, CV, and release epoch.

    External callers receive read-only `MappingProxyType` views and MUST mutate pin state
    exclusively through `PinRegistry` methods so `0 -> 1` / `1 -> 0` lifecycle transitions,
    rollback on failure, and monotonic `pin_release_epoch` wakeups stay strictly invariant.
    """

    def __init__(
        self,
        *,
        on_pin_acquired: Callable[[str], None] | None = None,
        on_pin_released: Callable[[str], None] | None = None,
        on_direct_swap_pin_acquired: Callable[[str], None] | None = None,
        on_direct_swap_pin_released: Callable[[str], None] | None = None,
    ) -> None:
        self._pin_lock = threading.RLock()
        self._pin_cv = threading.Condition(self._pin_lock)
        self._active_pins: dict[str, int] = {}
        self._direct_swapped_pins: dict[str, int] = {}
        self._active_pins_view: Mapping[str, int] = MappingProxyType(self._active_pins)
        self._direct_swapped_pins_view: Mapping[str, int] = MappingProxyType(self._direct_swapped_pins)
        self._pin_release_epoch: int = 0

        self._on_pin_acquired = on_pin_acquired
        self._on_pin_released = on_pin_released
        self._on_direct_swap_pin_acquired = on_direct_swap_pin_acquired
        self._on_direct_swap_pin_released = on_direct_swap_pin_released

    @property
    def pin_lock(self) -> threading.RLock:
        return self._pin_lock

    @property
    def pin_cv(self) -> threading.Condition:
        return self._pin_cv

    @property
    def active_pins(self) -> Mapping[str, int]:
        return self._active_pins_view

    @property
    def direct_swapped_pins(self) -> Mapping[str, int]:
        return self._direct_swapped_pins_view

    @property
    def pin_release_epoch(self) -> int:
        with self._pin_lock:
            return self._pin_release_epoch

    def set_lifecycle_callbacks(
        self,
        *,
        on_pin_acquired: Callable[[str], None] | None = None,
        on_pin_released: Callable[[str], None] | None = None,
        on_direct_swap_pin_acquired: Callable[[str], None] | None = None,
        on_direct_swap_pin_released: Callable[[str], None] | None = None,
    ) -> None:
        """Register transition callbacks invoked strictly on `0 -> 1` and `1 -> 0` pin transitions."""
        with self._pin_lock:
            self._on_pin_acquired = on_pin_acquired
            self._on_pin_released = on_pin_released
            self._on_direct_swap_pin_acquired = on_direct_swap_pin_acquired
            self._on_direct_swap_pin_released = on_direct_swap_pin_released

    def notify_pin_released_locked(self) -> int:
        """Increment `pin_release_epoch` and notify waiters (caller must hold `pin_lock`)."""
        self._pin_release_epoch += 1
        self._pin_cv.notify_all()
        return self._pin_release_epoch

    def _bind_external_compat(
        self,
        *,
        lock: threading.RLock | None = None,
        active_pins: dict[str, int] | None = None,
        direct_swapped_pins: dict[str, int] | None = None,
    ) -> None:
        """Deprecated compatibility adapter for legacy external stubs; public views remain read-only."""
        if lock is not None and self._pin_lock is not lock:
            self._pin_lock = lock
            self._pin_cv = threading.Condition(lock)
        if isinstance(active_pins, dict) and self._active_pins is not active_pins:
            self._active_pins = active_pins
            self._active_pins_view = MappingProxyType(self._active_pins)
        if isinstance(direct_swapped_pins, dict) and self._direct_swapped_pins is not direct_swapped_pins:
            self._direct_swapped_pins = direct_swapped_pins
            self._direct_swapped_pins_view = MappingProxyType(self._direct_swapped_pins)

    def pin_direct_swapped(self, cid: str) -> int:
        """Acquire a direct-swapped stream pin (no host->GPU swap-in); fires `on_direct_swap_pin_acquired` on `0 -> 1`."""
        with self._pin_lock:
            prev_a = self._active_pins.get(cid, 0)
            prev_d = self._direct_swapped_pins.get(cid, 0)
            new_d = prev_d + 1
            self._active_pins[cid] = prev_a + 1
            self._direct_swapped_pins[cid] = new_d
            if prev_d == 0 and callable(self._on_direct_swap_pin_acquired):
                try:
                    self._on_direct_swap_pin_acquired(cid)
                except BaseException:
                    self._direct_swapped_pins.pop(cid, None)
                    if prev_a <= 0:
                        self._active_pins.pop(cid, None)
                    else:
                        self._active_pins[cid] = prev_a
                    raise
            return new_d

    def unpin_direct_swapped(self, cid: str) -> int:
        """Release a direct-swapped stream pin; fires `on_direct_swap_pin_released` on `1 -> 0` and wakes waiters."""
        with self._pin_lock:
            prev_d = self._direct_swapped_pins.get(cid, 0)
            prev_a = self._active_pins.get(cid, 0)
            released_d = False
            released_any = False

            rem_d = prev_d - 1
            if rem_d <= 0:
                if prev_d > 0:
                    self._direct_swapped_pins.pop(cid, None)
                    released_d = True
                    released_any = True
                rem_d = 0
            else:
                self._direct_swapped_pins[cid] = rem_d

            rem_a = prev_a - 1
            if rem_a <= 0:
                if prev_a > 0:
                    self._active_pins.pop(cid, None)
                    released_any = True
            else:
                self._active_pins[cid] = rem_a

            try:
                if released_d and callable(self._on_direct_swap_pin_released):
                    self._on_direct_swap_pin_released(cid)
            finally:
                if released_any:
                    self.notify_pin_released_locked()
            return rem_d

    def pin_context(self, cid: str, *, direct_swapped: bool = False) -> int:
        """Acquire a context pin ref-count; fires `0 -> 1` lifecycle hook with rollback on failure."""
        if direct_swapped:
            with self._pin_lock:
                self.pin_direct_swapped(cid)
                return self._active_pins.get(cid, 0)
        with self._pin_lock:
            prev_a = self._active_pins.get(cid, 0)
            prev_d = self._direct_swapped_pins.get(cid, 0)
            prev_normal = max(0, prev_a - prev_d)
            new_a = prev_a + 1
            self._active_pins[cid] = new_a
            if prev_normal == 0 and callable(self._on_pin_acquired):
                try:
                    self._on_pin_acquired(cid)
                except BaseException:
                    if prev_a <= 0:
                        self._active_pins.pop(cid, None)
                    else:
                        self._active_pins[cid] = prev_a
                    raise
            return new_a

    def unpin_context(self, cid: str, *, direct_swapped: bool = False) -> int:
        """Release a context pin ref-count; fires `1 -> 0` lifecycle hook and increments `pin_release_epoch`."""
        if direct_swapped:
            with self._pin_lock:
                self.unpin_direct_swapped(cid)
                return self._active_pins.get(cid, 0)
        with self._pin_lock:
            prev_a = self._active_pins.get(cid, 0)
            prev_d = self._direct_swapped_pins.get(cid, 0)
            prev_normal = max(0, prev_a - prev_d)
            released_any = False
            rem_a = prev_a - 1
            if rem_a <= 0:
                if prev_a > 0:
                    self._active_pins.pop(cid, None)
                    released_any = True
                rem_a = 0
            else:
                self._active_pins[cid] = rem_a
            new_normal = max(0, rem_a - prev_d)
            released_normal = prev_normal > 0 and new_normal == 0

            try:
                if released_normal and callable(self._on_pin_released):
                    self._on_pin_released(cid)
            finally:
                if released_any:
                    self.notify_pin_released_locked()
            return rem_a

    def clear_context_pins(self, cid: str, *, invoke_callbacks: bool = False) -> None:
        """Force-remove all pins for `cid` (e.g. on context release) and notify waiters if any existed."""
        with self._pin_lock:
            prev_a = self._active_pins.pop(cid, 0)
            prev_d = self._direct_swapped_pins.pop(cid, 0)
            had_d = prev_d > 0
            had_normal = max(0, prev_a - prev_d) > 0
            try:
                if invoke_callbacks:
                    if had_d and callable(self._on_direct_swap_pin_released):
                        self._on_direct_swap_pin_released(cid)
                    if had_normal and callable(self._on_pin_released):
                        self._on_pin_released(cid)
            finally:
                if prev_a > 0 or prev_d > 0:
                    self.notify_pin_released_locked()

    def is_context_pinned(self, cid: str) -> bool:
        with self._pin_lock:
            return (
                int(self._active_pins.get(cid, 0)) > 0
                or int(self._direct_swapped_pins.get(cid, 0)) > 0
            )

    def is_direct_swapped_pinned(self, cid: str) -> bool:
        with self._pin_lock:
            return int(self._direct_swapped_pins.get(cid, 0)) > 0

    def pinned_context_ids(self) -> set[str]:
        with self._pin_lock:
            return (
                {cid for cid, cnt in self._active_pins.items() if cnt > 0}
                | {cid for cid, cnt in self._direct_swapped_pins.items() if cnt > 0}
            )

    @contextmanager
    def pinned_context(
        self,
        *cids: str,
        direct_swapped: bool = False,
        on_unpin: Callable[[str], None] | None = None,
    ) -> Iterator[None]:
        pinned: list[str] = []
        try:
            for cid in cids:
                self.pin_context(cid, direct_swapped=direct_swapped)
                pinned.append(cid)
            yield
        finally:
            for cid in reversed(pinned):
                self.unpin_context(cid, direct_swapped=direct_swapped)
                if callable(on_unpin):
                    on_unpin(cid)

    @contextmanager
    def direct_swapped_pinned_context(
        self,
        cid: str,
        *,
        on_unpin: Callable[[str], None] | None = None,
    ) -> Iterator[None]:
        self.pin_direct_swapped(cid)
        try:
            yield
        finally:
            self.unpin_direct_swapped(cid)
            if callable(on_unpin):
                on_unpin(cid)

    def wait_for_pin_release(
        self,
        *,
        epoch_before: int,
        deadline_s: float,
        exclude_ctx_ids: Iterable[str] = (),
        has_release_drain: bool = False,
        max_wait_s: float = 0.01,
    ) -> bool:
        """Wait for a concurrent pin drop or epoch advance; returns True if caller should retry."""
        excl = exclude_ctx_ids if isinstance(exclude_ctx_ids, (set, frozenset)) else set(exclude_ctx_ids)
        with self._pin_lock:
            if self._pin_release_epoch != int(epoch_before):
                return True
            now_s = time.perf_counter()
            if now_s >= float(deadline_s):
                return False
            other_pinned = any(
                cnt > 0 and cid not in excl for cid, cnt in self._active_pins.items()
            ) or any(
                cnt > 0 and cid not in excl for cid, cnt in self._direct_swapped_pins.items()
            )
            if not other_pinned and not has_release_drain:
                return False
            rem = float(deadline_s) - now_s
            self._pin_cv.wait(timeout=min(float(max_wait_s), max(0.001, rem)))
            return True


__all__ = ["PinRegistry"]
