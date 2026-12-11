"""Bridge to unmodified upstream `DiT-Serving/TetriServe` `DynStepScheduler` (Decision 5).

Imports `tetriserve.scheduler.dyn_step_scheduler.DynStepScheduler` directly from vendored
`third_party/tetriserve/` and drives its `dyn_slo_schedule_global_dp` global dynamic-programming
SLO scheduler with empirical A100 scaling curves (`e2e_scaling_efficiency.json`).

Note on unavailable SP degrees: upstream `DynStepScheduler._scale_up_ranks_to_fill_bubble`
treats missing keys (`-1.0`) as `< time_current`; therefore unavailable SP degrees are
encoded with a high sentinel denoising time (`1e6 s`) in the generated JSON so the unmodified
upstream DP and bubble-filler naturally select only empirically supported SP degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Any

_UNAVAILABLE_SENTINEL_S = 1_000_000.0

# Empirical Wave-0 A100-40GB PCIe SP=1 baseline timings (20-step BAGEL-7B-MoT verified on gpu06:
# 512x512 Turn-0 4.9683s / Turn-1 6.9340s; 1024x1024 Turn-0 19.4241s / Turn-1 25.4692s;
# Ulysses SP=2,4 are slower on 512x512 and on 1024x1024 multi-turn edit due to PCIe all-to-all).
DEFAULT_A100_BAGEL_SCALING: tuple[dict[str, Any], ...] = (
    # 512x512 (20 steps @ 248.4 ms/step = 4.9683s)
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 1, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.05, "avg_denoising_time": 4.9683, "steps": 20},
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 2, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.05, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 20},
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 4, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.05, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 20},
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 8, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.05, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 20},
    # 1024x1024 (20 steps @ 971.2 ms/step = 19.4241s)
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 1, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.08, "avg_denoising_time": 19.4241, "steps": 20},
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 2, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.08, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 20},
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 4, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.08, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 20},
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 8, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.08, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 20},
)

DEFAULT_A100_INTERNVLU_SCALING: tuple[dict[str, Any], ...] = (
    # 512x512 (16 steps @ ~145 ms/step = 2.32s)
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 1, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.04, "avg_denoising_time": 2.32, "steps": 16},
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 2, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.04, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 16},
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 4, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.04, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 16},
    {"bs": 1, "height": 512, "width": 512, "ulysses_degree": 8, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.04, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 16},
    # 1024x1024 (16 steps @ ~190 ms/step = 3.04s)
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 1, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.06, "avg_denoising_time": 3.04, "steps": 16},
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 2, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.06, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 16},
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 4, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.06, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 16},
    {"bs": 1, "height": 1024, "width": 1024, "ulysses_degree": 8, "ring_degree": 1, "mlp_world_size": 1, "avg_text_encoding_time": 0.06, "avg_denoising_time": _UNAVAILABLE_SENTINEL_S, "steps": 16},
)


def _ensure_tetriserve_importable() -> None:
    env_p = os.environ.get("TETRISERVE_REPO_DIR", "").strip()
    cands: list[Path] = []
    if env_p:
        cands.append(Path(env_p))
    repo_root = Path(__file__).resolve().parents[2]
    cands.append(repo_root / "third_party" / "tetriserve")
    for p in cands:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    # Upstream `perf_model.py` has an unused `import pandas as pd` at line 1; provide a minimal
    # stub only when pandas is absent in lightweight offline environments (never in Kairos image).
    if "pandas" not in sys.modules:
        try:
            import pandas  # noqa: F401
        except ImportError:
            pd_stub = types.ModuleType("pandas")
            pd_stub.__spec__ = importlib.machinery.ModuleSpec("pandas", loader=None)
            sys.modules["pandas"] = pd_stub

    # Upstream `tetriserve.xfuser.envs` inspects torch; only needed if torch is absent in a pure-Python test env.
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            pass


def write_scaling_efficiency_json(
    entries: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    path: Path | None = None,
) -> Path:
    """Write a TetriServe `E2ECostEstimator`-compatible JSON file with sentinel guards."""
    # Ensure every (height, width) present has SP in {1, 2, 4, 8} so upstream bubble-fill never KeyErrors.
    by_key: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    resolutions: set[tuple[int, int]] = set()
    for e in entries:
        h, w = int(e["height"]), int(e["width"])
        resolutions.add((h, w))
        by_key[(int(e.get("bs", 1)), h, w, int(e["ulysses_degree"]))] = dict(e)
    for h, w in sorted(resolutions):
        base = by_key.get((1, h, w, 1))
        steps = int(base["steps"]) if base else 20
        te = float(base["avg_text_encoding_time"]) if base else 0.05
        for sp in (1, 2, 4, 8):
            if (1, h, w, sp) not in by_key:
                by_key[(1, h, w, sp)] = {
                    "bs": 1,
                    "height": h,
                    "width": w,
                    "ulysses_degree": sp,
                    "ring_degree": 1,
                    "mlp_world_size": 1,
                    "avg_text_encoding_time": te,
                    "avg_denoising_time": _UNAVAILABLE_SENTINEL_S,
                    "steps": steps,
                }
    ordered = list(by_key.values())
    if path is None:
        fd, tmp_s = tempfile.mkstemp(prefix="tetriserve_scaling_", suffix=".json")
        os.close(fd)
        path = Path(tmp_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class PlannedDitBlock:
    req_id: int
    parallel_ranks: tuple[int, ...]
    sp_degree: int
    ulysses_degree: int
    ring_degree: int
    start_step: int
    end_step: int
    estimated_time_s: float


class TetriServeGlobalPlanner:
    """Thin wrapper driving unmodified upstream `DynStepScheduler(dyn_slo_schedule_global_dp)`."""

    def __init__(
        self,
        num_gpus: int,
        *,
        model_family: str = "bagel",
        scaling_efficiency_path: str | Path | None = None,
        schedule_logic: str = "dyn_slo_schedule_global_dp",
    ) -> None:
        _ensure_tetriserve_importable()
        from tetriserve.scheduler.dyn_step_scheduler import DynStepScheduler  # type: ignore
        from tetriserve.utils import get_current_time, reset_start_time  # type: ignore
        from tetriserve.xfuser.config import InputConfig  # type: ignore

        self._InputConfig = InputConfig
        self._get_current_time = get_current_time
        reset_start_time()

        self._tmp_json: Path | None = None
        if scaling_efficiency_path is not None and Path(scaling_efficiency_path).is_file():
            raw = json.loads(Path(scaling_efficiency_path).read_text(encoding="utf-8"))
            self._tmp_json = write_scaling_efficiency_json(raw)
            eff_path = str(self._tmp_json)
        else:
            defaults = DEFAULT_A100_INTERNVLU_SCALING if model_family == "internvl_u" else DEFAULT_A100_BAGEL_SCALING
            self._tmp_json = write_scaling_efficiency_json(defaults)
            eff_path = str(self._tmp_json)

        self.num_gpus = max(1, int(num_gpus))
        self.schedule_logic = str(schedule_logic)
        self.scheduler = DynStepScheduler(
            ranks=list(range(self.num_gpus)),
            schedule_logic=self.schedule_logic,
            e2e_scaling_efficiency_path=eff_path,
            use_cpp_optimizer=False,
        )
        self._next_req_id = 1
        self._active_reqs: dict[int, dict[str, Any]] = {}
        self.dp_calls: int = 0
        self.blocks_planned: int = 0
        self.sp_histogram: dict[int, int] = {}

    def submit_dit(
        self,
        *,
        prompt: str,
        height: int,
        width: int,
        num_inference_steps: int,
        latency_threshold_s: float,
        preferred_rank: int | None = None,
    ) -> int:
        req_id = self._next_req_id
        self._next_req_id += 1
        norm_h = 1024 if max(int(height), int(width)) >= 768 else 512
        ic = self._InputConfig(
            height=norm_h,
            width=norm_h,
            prompt=[prompt],
            batch_size=1,
            num_inference_steps=max(1, int(num_inference_steps)),
        )
        self.scheduler.add_request(
            request_id=req_id,
            sub_req_ids=[req_id],
            input_config=ic,
            arrival_time=float(self._get_current_time()),
            latency_threshold=max(0.5, float(latency_threshold_s)),
        )
        self._active_reqs[req_id] = {
            "remaining_steps": max(1, int(num_inference_steps)),
            "preferred_rank": preferred_rank,
        }
        return req_id

    def plan_blocks(self, free_ranks: list[int]) -> list[PlannedDitBlock]:
        """Run upstream `DynStepScheduler.schedule()` over currently free GPU ranks."""
        avail = sorted(set(int(r) for r in free_ranks))
        if not avail or not self.scheduler.request_tracker.get_requests():
            return []

        self.scheduler.ranks = list(avail)
        self.dp_calls += 1
        blocks = self.scheduler.schedule()
        planned: list[PlannedDitBlock] = []
        used_ranks: set[int] = set()

        for blk in blocks:
            for sr in blk.requests:
                req_id = int(sr.req_ids[0])
                ranks = tuple(int(r) for r in sr.parallel_ranks)
                if not ranks or any(r in used_ranks for r in ranks):
                    continue
                # Respect single-GPU KV affinity when session already holds KV state on a pinned rank.
                info = self._active_reqs.get(req_id, {})
                pref = info.get("preferred_rank")
                if len(ranks) == 1 and pref is not None and int(pref) in avail and int(pref) not in used_ranks:
                    ranks = (int(pref),)
                used_ranks.update(ranks)
                if req_id not in self.scheduler.running_requests:
                    self.scheduler.running_requests.append(req_id)
                sp = max(1, int(sr.sp_degree))
                self.blocks_planned += 1
                self.sp_histogram[sp] = self.sp_histogram.get(sp, 0) + 1
                planned.append(
                    PlannedDitBlock(
                        req_id=req_id,
                        parallel_ranks=ranks,
                        sp_degree=sp,
                        ulysses_degree=max(1, int(sr.attn_ulysses_degree)),
                        ring_degree=max(1, int(sr.attn_ring_degree)),
                        start_step=int(sr.start_step),
                        end_step=int(sr.end_step),
                        estimated_time_s=float(sr.estimated_time),
                    )
                )
        return planned

    def mark_finished(self, req_id: int) -> None:
        if req_id in self.scheduler.running_requests:
            self.scheduler.running_requests.remove(req_id)
        self._active_reqs.pop(req_id, None)
        rt = self.scheduler.request_tracker
        if req_id in rt.requests:
            del rt.requests[req_id]
        rt.req_id_to_sub_req_ids.pop(req_id, None)
        rt.sub_req_id_to_latent_images.pop(req_id, None)

    def stats(self) -> dict[str, Any]:
        return {
            "tetriserve_schedule_logic": self.schedule_logic,
            "tetriserve_dp_calls": self.dp_calls,
            "tetriserve_blocks_planned": self.blocks_planned,
            "tetriserve_sp_histogram": {str(k): v for k, v in sorted(self.sp_histogram.items())},
        }

    def close(self) -> None:
        if self._tmp_json is not None:
            try:
                self._tmp_json.unlink(missing_ok=True)
            except Exception:
                pass
            self._tmp_json = None
