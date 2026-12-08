"""Standalone monolithic architectural baselines (`Mono-DP`, `Mono-KVSwap`, `Naive-Offload`, `Graceful-Adm`)."""

from __future__ import annotations

from .driver import run_monolithic_baseline

__all__ = ["run_monolithic_baseline"]
