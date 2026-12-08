"""Narrow `ModelBackend` implementations: `BagelBackend`, `InternVLUBackend`, `SyntheticBackend`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import ClusterConfig
from .bagel import BagelBackend
from .base import ModelBackend
from .internvl_u import InternVLUBackend
from .synthetic import SyntheticBackend


def build_model_backend(
    *,
    rank: int,
    config: ClusterConfig,
    model_dir: Path,
    bench_root: Path,
    device_index: int = 0,
    numa_node: int = 0,
) -> ModelBackend:
    """Instantiate the concrete `ModelBackend` directly (zero wrapper shims)."""
    fam = config.model_family
    if fam == "synthetic":
        return SyntheticBackend(rank=rank, config=config, device_index=device_index, numa_node=numa_node)
    if fam == "bagel":
        return BagelBackend(
            rank=rank,
            config=config,
            model_dir=model_dir,
            bench_root=bench_root,
            device_index=device_index,
            numa_node=numa_node,
        )
    if fam == "internvl_u":
        return InternVLUBackend(
            rank=rank,
            config=config,
            model_dir=model_dir,
            vendor_dir=Path(config.vendor_dir) if config.vendor_dir else None,
            device_index=device_index,
            numa_node=numa_node,
        )
    raise ValueError(f"unsupported model_family={fam!r}")


__all__ = [
    "BagelBackend",
    "InternVLUBackend",
    "ModelBackend",
    "SyntheticBackend",
    "build_model_backend",
]
