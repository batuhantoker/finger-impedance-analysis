"""Failure-safe output publication for local analysis artifacts."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_output_path(path: str | Path, *, overwrite: bool = False) -> Iterator[Path]:
    """Publish a completed temporary file without exposing partial output."""
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.stem}-", suffix=destination.suffix, dir=destination.parent
    )
    temporary = Path(name)
    os.close(descriptor)
    try:
        yield temporary
        if overwrite:
            temporary.replace(destination)
        else:
            # Linking publishes without replacing an output created by another process.
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
