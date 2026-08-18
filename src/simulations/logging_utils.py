from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO


class _Tee:
    """Write text to multiple streams."""

    def __init__(self, *streams: TextIO) -> None:
        self._streams = streams

    def write(self, text: str) -> int:
        for stream in self._streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


@contextmanager
def tee_stdout_to_file(path: str | Path):
    """Mirror stdout to a UTF-8 text file while preserving console output."""
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    with log_path.open("w", encoding="utf-8") as log_file:
        sys.stdout = _Tee(original_stdout, log_file)
        try:
            yield log_path
        finally:
            sys.stdout = original_stdout
