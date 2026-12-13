"""Crash-safe file writes."""
import os
import time
from pathlib import Path

import torch


def atomic_torch_save(obj, path, *, retries: int = 5, delay: float = 0.2) -> None:
    """torch.save to a sibling temp file, fsync, then os.replace onto path.

    A crash mid-write leaves the previous file intact. On Windows os.replace raises PermissionError
    while a reader holds the target open, so it is retried briefly before giving up.
    """
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(retries):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(delay)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
