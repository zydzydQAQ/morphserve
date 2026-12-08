"""Faithful OSDI '26 TetriServe baseline driven by unmodified `DiT-Serving/TetriServe` (Decision 5)."""

from .driver import run_tetriserve_baseline
from .scheduler_bridge import (
    DEFAULT_A100_BAGEL_SCALING,
    DEFAULT_A100_INTERNVLU_SCALING,
    TetriServeGlobalPlanner,
    write_scaling_efficiency_json,
)

__all__ = [
    "DEFAULT_A100_BAGEL_SCALING",
    "DEFAULT_A100_INTERNVLU_SCALING",
    "TetriServeGlobalPlanner",
    "run_tetriserve_baseline",
    "write_scaling_efficiency_json",
]
