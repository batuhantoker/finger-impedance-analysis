"""Shared policies for versioned analysis archives."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def validate_schema_version(value: np.ndarray, source: str | Path) -> None:
    """Require the supported version without truncating numeric values."""
    version = np.asarray(value)
    if version.size != 1:
        raise ValueError(f"{source}: 'schema_version' must be 2")
    item = version.item()
    if isinstance(item, bytes):
        item = item.decode("ascii", errors="replace")
    if str(item).lower().removeprefix("v") not in {"2", "2.0"}:
        raise ValueError(f"{source}: 'schema_version' must be 2")


def validate_proxy_metrics(
    co_contraction: np.ndarray, proxy: np.ndarray, source: str | Path
) -> None:
    """Check the domains of finite, shape-validated activation metrics."""
    if np.any((co_contraction < 0) | (co_contraction > 1)):
        raise ValueError(f"{source}: 'co_contraction_index' must be in [0, 1]")
    if np.any(proxy < 0):
        raise ValueError(f"{source}: 'stiffness_proxy' must be non-negative")


def validate_unique_paths(paths: Sequence[Path]) -> None:
    """Reject repeated files, including symlink and hard-link aliases."""
    seen: dict[tuple[int, int], Path] = {}
    for path in paths:
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in seen:
            raise ValueError(f"duplicate input file: {path} refers to {seen[identity]}")
        seen[identity] = path
