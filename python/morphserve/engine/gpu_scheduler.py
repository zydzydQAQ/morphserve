"""Per-GPU exclusive memory/slack scheduling (`MemorySlackGpuLock`) and late-binding work-stealing (`ClusterWorkStealPool`)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import ctypes
import time
from typing import Any, Callable

from morphserve._core import encode_json, get_core_lib, gpu_queue_op, last_error
from morphserve.router import ClusterTopologyProfile

MIB = 1024**2


def _select_waiter_python_fallback(
    waiters: list[dict[str, Any]],
    *,
    mode: str,
    now_ms: float,
    live_free_mem_bytes: int,
    max_wait_aging_ms: float,
    max_bypasses: int,
) -> int:
    """Offline pure-Python mirror of C++ `GpuWaitQueueScheduler` used ONLY when `use_cpp=False` in unit tests."""
    if len(waiters) <= 1 or mode == "fcfs":
        return int(min(waiters, key=lambda w: (float(w["enqueue_ms"]), int(w["waiter_id"])))["waiter_id"])

    def _slack(w: dict[str, Any]) -> float:
        dl = float(w.get("slo_deadline_ms", 0.0))
        return float("inf") if dl <= 0.0 else (dl - now_ms - max(0.0, float(w.get("est_exec_ms", 0.0))))

    def _fits(w: dict[str, Any]) -> bool:
        m = int(w.get("est_mem_bytes", 0))
        return m <= 0 or m <= live_free_mem_bytes

    def _is_feasible(w: dict[str, Any]) -> bool:
        return float(w.get("slo_deadline_ms", 0.0)) <= 0.0 or _slack(w) >= 0.0

    def _bucket(w: dict[str, Any]) -> int:
        if not _is_feasible(w):
            return 2
        return 0 if bool(w.get("session_slo_intact", True)) else 1

    max_aging = max(0.0, float(max_wait_aging_ms))

    def _is_hard_expired_starving(w: dict[str, Any]) -> bool:
        waited = max(0.0, now_ms - float(w.get("enqueue_ms", now_ms)))
        return max_aging > 0.0 and waited >= 2.0 * max_aging

    def _bypass_kills_shorter_feasible(w: dict[str, Any]) -> bool:
        w_exec = max(0.0, float(w.get("est_exec_ms", 0.0)))
        if w_exec <= 0.0:
            return False
        w_wid = int(w["waiter_id"])
        w_prio = int(w.get("op_priority", 1))
        for other in waiters:
            if int(other["waiter_id"]) == w_wid or int(other.get("op_priority", 1)) != w_prio:
                continue
            o_dl = float(other.get("slo_deadline_ms", 0.0))
            if (not _fits(other)) or (not _is_feasible(other)) or o_dl <= 0.0:
                continue
            o_exec = max(0.0, float(other.get("est_exec_ms", 0.0)))
            if o_exec < w_exec and (now_ms + w_exec + o_exec) > o_dl:
                return True
        return False

    def _is_starving(w: dict[str, Any]) -> bool:
        waited = max(0.0, now_ms - float(w.get("enqueue_ms", now_ms)))
        if max_aging > 0.0 and waited >= max_aging:
            return True
        if max_bypasses <= 0 or not _is_feasible(w):
            return False
        kills_shorter = _bypass_kills_shorter_feasible(w)
        if _fits(w):
            return (not kills_shorter) and (int(w.get("bypass_count", 0)) >= max_bypasses)
        eff_max_byp = (2 * max_bypasses) if (kills_shorter and max_bypasses >= 4) else max_bypasses
        return int(w.get("bypass_count", 0)) >= eff_max_byp

    min_feasible_fit_prio = min(
        (int(w.get("op_priority", 1)) for w in waiters if _fits(w) and _is_feasible(w)),
        default=(1 << 30),
    )
    urgent = [
        w
        for w in waiters
        if _is_hard_expired_starving(w)
        or (
            _is_starving(w)
            and (
                (int(w.get("op_priority", 1)) <= min_feasible_fit_prio)
                if _is_feasible(w)
                else (int(w.get("op_priority", 1)) < min_feasible_fit_prio)
            )
        )
    ]
    if urgent:
        best_urgent = min(
            urgent,
            key=lambda w: (
                int(w.get("op_priority", 1)),
                0 if _fits(w) else 1,
                float(w.get("enqueue_ms", 0.0)),
                int(w["waiter_id"]),
            ),
        )
        return int(best_urgent["waiter_id"])

    fitting = [w for w in waiters if _fits(w)]
    if not fitting:
        return int(min(waiters, key=lambda w: (int(w["est_mem_bytes"]), float(w["enqueue_ms"]), int(w["waiter_id"])))["waiter_id"])

    best_key = min((int(w.get("op_priority", 1)), _bucket(w)) for w in fitting)
    top = [w for w in fitting if (int(w.get("op_priority", 1)), _bucket(w)) == best_key]
    if best_key[1] == 0:
        edf = sorted(
            top,
            key=lambda w: (
                float(w["slo_deadline_ms"]) if float(w.get("slo_deadline_ms", 0.0)) > 0.0 else float("inf"),
                _slack(w),
                max(0.0, float(w.get("est_exec_ms", 0.0))),
                float(w["enqueue_ms"]),
                int(w["waiter_id"]),
            ),
        )
        t_cur, all_ok = now_ms, True
        for w in edf:
            t_cur += max(0.0, float(w.get("est_exec_ms", 0.0)))
            dl = float(w.get("slo_deadline_ms", 0.0))
            if dl > 0.0 and t_cur > dl:
                all_ok = False
                break
        if all_ok:
            return int(edf[0]["waiter_id"])
        if mode == "session_utility":
            def _ukey(w: dict[str, Any]) -> tuple[float, float, float, int]:
                ex = max(1.0, float(w.get("est_exec_ms", 1.0)))
                sunk_b = min(3.0, max(0.0, float(w.get("sunk_compute_ms", 0.0))) / 15000.0)
                util = 1.0 + 1.5 * float(max(0, int(w.get("completed_turns", 0)))) + sunk_b
                return (-(util / ex), _slack(w), float(w["enqueue_ms"]), int(w["waiter_id"]))

            return int(min(top, key=_ukey)["waiter_id"])
        return int(
            min(
                top,
                key=lambda w: (
                    int(max(1.0, float(w.get("est_exec_ms", 1.0))) // 250.0),
                    -max(0, int(w.get("completed_turns", 0))),
                    max(1.0, float(w.get("est_exec_ms", 1.0))),
                    _slack(w),
                    float(w["enqueue_ms"]),
                    int(w["waiter_id"]),
                ),
            )["waiter_id"]
        )
    return int(
        min(
            top,
            key=lambda w: (
                _slack(w) if best_key[1] == 1 else max(0.0, float(w.get("est_exec_ms", 0.0))),
                float(w["enqueue_ms"]),
                int(w["waiter_id"]),
            ),
        )["waiter_id"]
    )


class MemorySlackGpuLock:
    """Async per-GPU exclusive lock delegating waiter selection to C++ `GpuWaitQueueScheduler`."""

    def __init__(
        self,
        gpu_id: int,
        *,
        mode: str = "memory_slack",
        max_wait_aging_ms: float = 45000.0,
        max_bypasses: int = 5,
        free_mem_provider: Callable[[int], int] | None = None,
        on_idle_cb: Callable[[int], None] | None = None,
        peer_locks_provider: Callable[[], list["MemorySlackGpuLock"]] | None = None,
        modality_sticky_enabled: bool = False,
        resident_alpha_provider: Callable[[int], float] | None = None,
        modality_sticky_max_streak: int = 4,
        modality_sticky_ar_urgent_slack_ms: float = 1200.0,
        use_cpp: bool = True,
    ) -> None:
        self.gpu_id, self.mode = int(gpu_id), str(mode)
        self._max_wait_aging_ms, self._max_bypasses = float(max_wait_aging_ms), int(max_bypasses)
        self._free_mem_provider, self._on_idle_cb, self._peer_locks_provider = free_mem_provider, on_idle_cb, peer_locks_provider
        self._modality_sticky_enabled = bool(modality_sticky_enabled)
        self._resident_alpha_provider = resident_alpha_provider
        self._modality_sticky_max_streak = max(1, int(modality_sticky_max_streak))
        self._modality_sticky_ar_urgent_slack_ms = max(0.0, float(modality_sticky_ar_urgent_slack_ms))
        self._modality_streak_kind: str | None = None
        self._modality_streak_count: int = 0
        self._modality_sticky_boosts_total: int = 0
        self._fast_dispatches_total: int = 0
        self._lib: Any = None
        self._handle = 0
        if use_cpp:
            self._lib = get_core_lib()
            h = int(self._lib.ms_gpu_queue_create(encode_json({"mode": self.mode, "max_wait_aging_ms": self._max_wait_aging_ms, "max_bypasses": self._max_bypasses})) or 0)
            if h == 0:
                raise RuntimeError(f"ms_gpu_queue_create failed: {last_error(self._lib)}")
            self._handle = h
        self._locked, self._holder_start_ms, self._holder_est_exec_ms, self._seq = False, 0.0, 0.0, 0
        self._waiters: list[tuple[dict[str, Any], asyncio.Future[int]]] = []

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h and self._lib is not None:
            self._handle = 0
            try:
                self._lib.ms_gpu_queue_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def set_on_idle_cb(self, cb: Callable[[int], None] | None) -> None:
        self._on_idle_cb = cb

    def locked(self) -> bool:
        return self._locked

    def has_waiters(self) -> bool:
        return any(not f.done() for _, f in self._waiters)

    @staticmethod
    def _normalize_op_kind(op_kind: Any) -> str:
        return "ar" if str(op_kind) == "ar" else "dit"

    def _record_modality_dispatch(self, op_kind: Any) -> None:
        norm = self._normalize_op_kind(op_kind)
        if self._modality_streak_kind == norm:
            self._modality_streak_count += 1
        else:
            self._modality_streak_kind = norm
            self._modality_streak_count = 1

    def _resolve_resident_modality(self) -> str | None:
        if self._resident_alpha_provider is not None:
            try:
                alpha = float(self._resident_alpha_provider(self.gpu_id))
            except Exception:
                return None
            if alpha >= 0.9:
                return "dit"
            if alpha <= 0.1:
                return "ar"
            return None
        return self._modality_streak_kind

    def _apply_modality_sticky_priorities(
        self,
        waiter_specs: list[dict[str, Any]],
        now_ms: float,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Apply bounded modality-sticky priority boost matching the GPU's resident expert unless AR EDF is urgent."""
        if (not self._modality_sticky_enabled) or self.mode == "fcfs" or len(waiter_specs) <= 1:
            return waiter_specs, None
        resident_mod = self._resolve_resident_modality()
        if resident_mod not in ("ar", "dit"):
            return waiter_specs, None

        matching = [w for w in waiter_specs if self._normalize_op_kind(w.get("op_kind", "dit")) == resident_mod]
        opposite = [w for w in waiter_specs if self._normalize_op_kind(w.get("op_kind", "dit")) != resident_mod]
        if not matching or not opposite:
            return waiter_specs, None

        if self._modality_streak_kind == resident_mod and self._modality_streak_count >= self._modality_sticky_max_streak:
            return waiter_specs, None

        for w in opposite:
            waited = max(0.0, now_ms - float(w.get("enqueue_ms", now_ms)))
            dl = float(w.get("slo_deadline_ms", 0.0))
            slack = float("inf") if dl <= 0.0 else (dl - now_ms - max(0.0, float(w.get("est_exec_ms", 0.0))))
            feasible = (dl <= 0.0) or (slack >= 0.0)
            if self._max_wait_aging_ms > 0.0 and waited >= self._max_wait_aging_ms:
                return waiter_specs, None
            if self._max_bypasses > 0 and int(w.get("bypass_count", 0)) >= self._max_bypasses and feasible:
                return waiter_specs, None

        if resident_mod == "dit":
            for w in opposite:
                dl = float(w.get("slo_deadline_ms", 0.0))
                if dl <= 0.0:
                    continue
                slack = dl - now_ms - max(0.0, float(w.get("est_exec_ms", 0.0)))
                if slack <= self._modality_sticky_ar_urgent_slack_ms and (slack >= 0.0 or bool(w.get("session_slo_intact", True))):
                    return waiter_specs, None

        boosted = [
            dict(
                w,
                op_priority=(
                    0
                    if self._normalize_op_kind(w.get("op_kind", "dit")) == resident_mod
                    else max(1, int(w.get("op_priority", 1)) + 1)
                ),
            )
            for w in waiter_specs
        ]
        return boosted, resident_mod

    def try_claim_for_steal(self, est_exec_ms: float = 0.0, *, op_kind: str = "dit") -> bool:
        """Atomically claim this idle GPU lock on behalf of a stolen waiter from a busy peer."""
        if self._locked or self.has_waiters():
            return False
        self._locked = True
        self._holder_start_ms = float(time.perf_counter() * 1000.0)
        self._holder_est_exec_ms = float(max(0.0, est_exec_ms))
        self._record_modality_dispatch(op_kind)
        return True

    def stealable_waiters(self) -> list[dict[str, Any]]:
        """Snapshot of currently queued waiters eligible for late-binding peer work-stealing."""
        return [s for (s, f) in self._waiters if (not f.done()) and bool(s.get("stealable", False))]

    def try_steal_waiter(self, waiter_id: int, dst_gpu: int) -> bool:
        """Atomically remove `waiter_id` from this GPU's wait queue and resolve it to `dst_gpu`."""
        target_wid = int(waiter_id)
        for idx, (s, f) in enumerate(self._waiters):
            if int(s["waiter_id"]) == target_wid:
                if f.done():
                    return False
                self._waiters.pop(idx)
                f.set_result(int(dst_gpu))
                return True
        return False

    def update_holder_exec_ms(self, est_exec_ms: float) -> None:
        if self._locked:
            self._holder_start_ms = time.perf_counter() * 1000.0
            self._holder_est_exec_ms = max(0.0, float(est_exec_ms))

    def feasible_wait_ms(self, now_ms: float | None = None) -> float:
        t_now = (time.perf_counter() * 1000.0) if now_ms is None else float(now_ms)
        rem_active = (max(250.0, self._holder_est_exec_ms - max(0.0, t_now - self._holder_start_ms)) if self._holder_est_exec_ms > 0.0 else 250.0) if self._locked else 0.0
        queued_feasible = 0.0
        hard_age_ms = 1.85 * self._max_wait_aging_ms if self._max_wait_aging_ms > 0.0 else 0.0
        for spec, fut in self._waiters:
            if fut.done():
                continue
            ex = max(0.0, float(spec.get("est_exec_ms", 0.0)))
            if hard_age_ms > 0.0 and (t_now - float(spec.get("enqueue_ms", t_now)) + rem_active) >= hard_age_ms:
                queued_feasible += ex
            elif bool(spec.get("session_slo_intact", True)):
                dl = float(spec.get("slo_deadline_ms", 0.0))
                if dl <= 0.0 or (dl - t_now - ex) >= 0.0:
                    queued_feasible += ex
        return rem_active + queued_feasible

    def wait_ahead_of_ms(self, waiter_id: int, now_ms: float | None = None) -> float:
        """Estimated wait time strictly AHEAD of `waiter_id` (excludes `waiter_id`'s own `est_exec_ms`)."""
        t_now = (time.perf_counter() * 1000.0) if now_ms is None else float(now_ms)
        rem_active = (max(250.0, self._holder_est_exec_ms - max(0.0, t_now - self._holder_start_ms)) if self._holder_est_exec_ms > 0.0 else 250.0) if self._locked else 0.0
        target_wid = int(waiter_id)
        target_spec = next((s for s, f in self._waiters if (not f.done()) and int(s["waiter_id"]) == target_wid), None)
        if target_spec is None:
            return rem_active
        target_prio, target_enq = int(target_spec.get("op_priority", 1)), float(target_spec.get("enqueue_ms", t_now))
        ahead_ms = 0.0
        for s, f in self._waiters:
            if f.done() or int(s["waiter_id"]) == target_wid:
                continue
            sp, se = int(s.get("op_priority", 1)), float(s.get("enqueue_ms", t_now))
            if sp < target_prio or (sp == target_prio and (se, int(s["waiter_id"])) < (target_enq, target_wid)):
                if not bool(s.get("session_slo_intact", True)):
                    continue
                ex = max(0.0, float(s.get("est_exec_ms", 0.0)))
                dl = float(s.get("slo_deadline_ms", 0.0))
                if dl <= 0.0 or (dl - t_now - ex) >= 0.0:
                    ahead_ms += ex
        return rem_active + ahead_ms

    def stats(self) -> dict[str, int]:
        if not self._handle or self._lib is None:
            return {
                "dispatches_total": int(self._fast_dispatches_total),
                "reorders_total": 0,
                "memory_bypasses_total": 0,
                "starvation_promotions_total": 0,
                "modality_sticky_boosts_total": int(self._modality_sticky_boosts_total),
            }
        out = {k: int(v) for k, v in gpu_queue_op(self._handle, "stats", lib=self._lib).items()}
        out["dispatches_total"] = int(out.get("dispatches_total", 0)) + int(self._fast_dispatches_total)
        out["modality_sticky_boosts_total"] = int(self._modality_sticky_boosts_total)
        return out

    async def acquire_with_steal(
        self,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
        stealable: bool = False,
        op_kind: str = "dit",
    ) -> int:
        """Acquire this GPU lock or be atomically stolen onto an idle peer GPU; returns the granted GPU ID."""
        if not self._locked and not self._waiters:
            self._locked, self._holder_start_ms, self._holder_est_exec_ms = True, time.perf_counter() * 1000.0, max(0.0, float(est_exec_ms))
            self._record_modality_dispatch(op_kind)
            return self.gpu_id
        fut: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._seq += 1
        entry = (
            {
                "waiter_id": self._seq, "enqueue_ms": time.perf_counter() * 1000.0, "est_mem_bytes": max(0, int(est_mem_bytes)),
                "est_exec_ms": max(0.0, float(est_exec_ms)), "slo_deadline_ms": max(0.0, float(slo_deadline_ms)),
                "op_priority": int(op_priority), "bypass_count": 0, "session_slo_intact": bool(session_slo_intact),
                "completed_turns": int(max(0, completed_turns)), "sunk_compute_ms": float(max(0.0, sunk_compute_ms)),
                "state_bytes": int(max(0, state_bytes)), "src_gpu": int(src_gpu if src_gpu >= 0 else self.gpu_id),
                "stealable": bool(stealable), "op_kind": str(op_kind),
            },
            fut,
        )
        self._waiters.append(entry)
        try:
            granted_gpu = await fut
        except BaseException:
            if not fut.done():
                try:
                    self._waiters.remove(entry)
                except ValueError:
                    pass
            elif not fut.cancelled():
                granted = int(fut.result())
                if granted == self.gpu_id:
                    self.release()
                elif self._peer_locks_provider is not None:
                    peers = self._peer_locks_provider()
                    if 0 <= granted < len(peers):
                        peers[granted].release()
            raise
        return int(granted_gpu)

    async def acquire(
        self,
        *,
        est_mem_bytes: int = 0,
        est_exec_ms: float = 0.0,
        slo_deadline_ms: float = 0.0,
        op_priority: int = 1,
        session_slo_intact: bool = True,
        completed_turns: int = 0,
        sunk_compute_ms: float = 0.0,
        state_bytes: int = 0,
        src_gpu: int = -1,
        op_kind: str = "dit",
    ) -> bool:
        await self.acquire_with_steal(
            est_mem_bytes=est_mem_bytes, est_exec_ms=est_exec_ms, slo_deadline_ms=slo_deadline_ms,
            op_priority=op_priority, session_slo_intact=session_slo_intact, completed_turns=completed_turns,
            sunk_compute_ms=sunk_compute_ms, state_bytes=state_bytes, src_gpu=src_gpu, stealable=False,
            op_kind=op_kind,
        )
        return True

    def release(self) -> None:
        if not self._locked:
            raise RuntimeError("MemorySlackGpuLock.release() called on unlocked lock")
        self._waiters = [(s, f) for s, f in self._waiters if not f.done()]
        if not self._waiters:
            self._locked, self._holder_start_ms, self._holder_est_exec_ms = False, 0.0, 0.0
            self._modality_streak_count = 0
            if self._on_idle_cb is not None:
                self._on_idle_cb(self.gpu_id)
            return
        rem_by_id: dict[int, dict[str, Any]] = {}
        sticky_mod: str | None = None
        used_fallback = False
        if len(self._waiters) == 1 or self.mode == "fcfs":
            chosen_spec = min(
                (s for s, _ in self._waiters),
                key=lambda w: (float(w.get("enqueue_ms", 0.0)), int(w["waiter_id"])),
            )
            chosen_wid = int(chosen_spec["waiter_id"])
            self._fast_dispatches_total += 1
        else:
            live_free = 0
            if self._free_mem_provider is not None:
                try:
                    live_free = max(0, int(self._free_mem_provider(self.gpu_id)))
                except Exception:
                    live_free = 0
            now_ms = float(time.perf_counter() * 1000.0)
            raw_specs = [s for s, _ in self._waiters]
            eval_specs, sticky_mod = self._apply_modality_sticky_priorities(raw_specs, now_ms)
            if self._handle and self._lib is not None:
                resp = gpu_queue_op(self._handle, "select", {"waiters": eval_specs, "now_ms": now_ms, "live_free_mem_bytes": live_free}, lib=self._lib)
                sel = resp.get("selected")
                rem_by_id = {int(w["waiter_id"]): w for w in resp.get("remaining_waiters", [])}
                chosen_wid = int(sel["waiter_id"]) if isinstance(sel, Mapping) else int(self._waiters[0][0]["waiter_id"])
            else:
                used_fallback = True
                chosen_wid = _select_waiter_python_fallback(
                    eval_specs,
                    mode=self.mode, now_ms=now_ms, live_free_mem_bytes=live_free,
                    max_wait_aging_ms=self._max_wait_aging_ms, max_bypasses=self._max_bypasses,
                )
                self._fast_dispatches_total += 1
        chosen_fut: asyncio.Future[int] | None = None
        chosen_est = 0.0
        chosen_kind = "dit"
        chosen_enq_key: tuple[float, int] | None = None
        for s, _ in self._waiters:
            if int(s["waiter_id"]) == chosen_wid:
                chosen_enq_key = (float(s.get("enqueue_ms", 0.0)), chosen_wid)
                break
        next_waiters: list[tuple[dict[str, Any], asyncio.Future[int]]] = []
        for s, f in self._waiters:
            wid = int(s["waiter_id"])
            if wid == chosen_wid and chosen_fut is None:
                chosen_fut, chosen_est = f, max(0.0, float(s.get("est_exec_ms", 0.0)))
                chosen_kind = str(s.get("op_kind", "dit"))
            else:
                if wid in rem_by_id:
                    s["bypass_count"] = int(rem_by_id[wid].get("bypass_count", s.get("bypass_count", 0)))
                elif used_fallback and chosen_enq_key is not None and (float(s.get("enqueue_ms", 0.0)), wid) < chosen_enq_key:
                    s["bypass_count"] = int(s.get("bypass_count", 0)) + 1
                next_waiters.append((s, f))
        self._waiters = next_waiters
        if chosen_fut is not None and not chosen_fut.done():
            self._holder_start_ms, self._holder_est_exec_ms = time.perf_counter() * 1000.0, chosen_est
            self._record_modality_dispatch(chosen_kind)
            if sticky_mod is not None and self._normalize_op_kind(chosen_kind) == sticky_mod:
                self._modality_sticky_boosts_total += 1
            chosen_fut.set_result(self.gpu_id)
        else:
            self._locked, self._holder_start_ms, self._holder_est_exec_ms = False, 0.0, 0.0
            self._modality_streak_count = 0
            if self._on_idle_cb is not None:
                self._on_idle_cb(self.gpu_id)

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class ClusterWorkStealPool:
    """Innovation 4: Strictly causal, state-cost-aware late-binding work-stealing across peer GPUs."""

    def __init__(
        self,
        locks: list[MemorySlackGpuLock],
        topo: ClusterTopologyProfile,
        *,
        free_mem_provider: Callable[[int], int],
        morph_cost_provider: Callable[[int, Mapping[str, Any]], float] | None = None,
        can_steal_to_gpu: Callable[[int, Mapping[str, Any]], bool] | None = None,
        worker_states_provider: Callable[[], Mapping[int, Any] | None] | None = None,
        max_inter_node_state_bytes: int = 128 * MIB,
        hysteresis_ms: float = 300.0,
        enabled: bool = True,
    ) -> None:
        self.locks, self.topo, self.free_mem_provider = locks, topo, free_mem_provider
        self.morph_cost_provider = morph_cost_provider or (lambda _g, _s: 0.0)
        self.can_steal_to_gpu = can_steal_to_gpu or (lambda _g, _s: True)
        self.worker_states_provider = worker_states_provider
        self.max_inter_node_state_bytes = int(max(0, max_inter_node_state_bytes))
        self.hysteresis_ms = float(max(0.0, hysteresis_ms))
        self.enabled = bool(enabled)
        self.work_steals_total: int = 0
        self._in_steal: bool = False
        self._active_ws_snap: Mapping[int, Any] | None = None

    def current_worker_state(self, gpu_id: int) -> Any | None:
        """Return cached `WorkerState` for `gpu_id` during an active `on_gpu_idle` callback (O(1), 0 RPCs)."""
        snap = self._active_ws_snap
        return snap.get(int(gpu_id)) if snap is not None else None

    def estimate_ship_ms(self, src_gpu: int, dst_gpu: int, state_bytes: int) -> float:
        if src_gpu < 0 or src_gpu == dst_gpu or state_bytes <= 0:
            return 0.0
        bw_gbps = max(0.5, float(self.topo.effective_p2p_gbps(src_gpu, dst_gpu)))
        handoff_ms = float(self.topo.intra_node_handoff_ms if self.topo.same_node(src_gpu, dst_gpu) else self.topo.inter_node_handoff_ms)
        return (float(state_bytes) / (bw_gbps * 1e9)) * 1000.0 + handoff_ms

    def on_gpu_idle(self, idle_gpu: int, *, now_ms: float | None = None) -> int | None:
        """Attempt to atomically steal one qualifying waiter onto `idle_gpu`. Returns stolen `waiter_id` or `None`."""
        if (not self.enabled) or self._in_steal or idle_gpu < 0 or idle_gpu >= len(self.locks):
            return None
        idle_lock = self.locks[idle_gpu]
        if idle_lock.locked() or idle_lock.has_waiters():
            return None
        self._in_steal = True
        try:
            ws_snap = self.worker_states_provider() if self.worker_states_provider is not None else None
            self._active_ws_snap = ws_snap
            t_now = float(time.perf_counter() * 1000.0) if now_ms is None else float(now_ms)
            if ws_snap is not None and idle_gpu in ws_snap:
                idle_free_b = max(0, int(ws_snap[idle_gpu].kv_free_bytes))
            else:
                idle_free_b = max(0, int(self.free_mem_provider(idle_gpu)))
            best_score: tuple[int, float, float] | None = None
            best_src_lock: MemorySlackGpuLock | None = None
            best_spec: dict[str, Any] | None = None
            for src_gpu, src_lock in enumerate(self.locks):
                if src_gpu == idle_gpu:
                    continue
                for spec in src_lock.stealable_waiters():
                    t_wait_src = float(src_lock.wait_ahead_of_ms(int(spec["waiter_id"]), t_now))
                    if t_wait_src <= self.hysteresis_ms or not self.can_steal_to_gpu(idle_gpu, spec):
                        continue
                    est_mem = int(spec.get("est_mem_bytes", 0))
                    if est_mem > 0 and est_mem > idle_free_b:
                        continue
                    state_b = max(0, int(spec.get("state_bytes", 0)))
                    origin_gpu = int(spec.get("src_gpu", src_gpu))
                    if origin_gpu >= 0 and origin_gpu != idle_gpu and (not self.topo.same_node(origin_gpu, idle_gpu)) and state_b > self.max_inter_node_state_bytes:
                        continue
                    t_ship = self.estimate_ship_ms(origin_gpu, idle_gpu, state_b)
                    t_morph = max(0.0, float(self.morph_cost_provider(idle_gpu, spec)))
                    net_gain_ms = t_wait_src - (t_ship + t_morph + self.hysteresis_ms)
                    if net_gain_ms <= 0.0:
                        continue
                    intact_flag = 1 if bool(spec.get("session_slo_intact", True)) else 0
                    sunk_b = min(3.0, max(0.0, float(spec.get("sunk_compute_ms", 0.0))) / 15000.0)
                    util = 1.0 + 1.5 * float(max(0, int(spec.get("completed_turns", 0)))) + sunk_b
                    score = (intact_flag, util, net_gain_ms)
                    if best_score is None or score > best_score:
                        best_score, best_src_lock, best_spec = score, src_lock, spec
            if best_src_lock is None or best_spec is None:
                return None
            if not idle_lock.try_claim_for_steal(
                est_exec_ms=float(best_spec.get("est_exec_ms", 0.0)),
                op_kind=str(best_spec.get("op_kind", "dit")),
            ):
                return None
            wid = int(best_spec["waiter_id"])
            if best_src_lock.try_steal_waiter(wid, idle_gpu):
                self.work_steals_total += 1
                return wid
            idle_lock.release()
            return None
        finally:
            self._active_ws_snap = None
            self._in_steal = False


__all__ = ["ClusterWorkStealPool", "MemorySlackGpuLock"]
