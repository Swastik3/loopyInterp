"""Atomic writes for experiment datasets and results."""

import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any


def replace_file(source: Path, destination: Path) -> None:
    """Retry brief file-sharing locks from Windows sync or antivirus services."""
    for attempt in range(6):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically replace the data, including on an interrupted overwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


