"""Standalone Static-Fission disaggregated baseline (`4U:4G`, `2U:6G`, `6U:2G`, with & without PyTorch CPU KV swap)."""

from __future__ import annotations

from .driver import resolve_static_fission_ranks, run_static_fission_baseline

__all__ = ["resolve_static_fission_ranks", "run_static_fission_baseline"]
