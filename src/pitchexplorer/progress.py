"""Progress reporting and cooperative cancellation for long-running library work.

Long operations accept a `progress(stage, done, total)` callback (total 0 = unknown). To cancel,
the callback raises `Cancelled`; operations call it often enough to stop within about a second
and leave the data directory consistent (finished work is kept, partial work is discarded).
"""

from __future__ import annotations

from collections.abc import Callable

Progress = Callable[[str, int, int], None]


class Cancelled(Exception):
    """Raised (normally from a progress callback) to abort a long operation."""


def report(progress: Progress | None, stage: str, done: int, total: int = 0) -> None:
    if progress is not None:
        progress(stage, done, total)
