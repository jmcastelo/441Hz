"""Playlists (extended M3U, UTF-8) of songs or of passages.

Passages carry VLC's start/stop options, so VLC plays just the passage; other players ignore
those lines and play the whole song.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Entry:
    path: str
    title: str
    duration: float = -1.0          # seconds, -1 if unknown
    start: float | None = None      # passage start (s)
    stop: float | None = None       # passage end (s)


def write_m3u(path: str | Path, entries: list[Entry]) -> None:
    lines = ["#EXTM3U"]
    for e in entries:
        length = e.stop - e.start if e.start is not None and e.stop is not None else e.duration
        lines.append(f"#EXTINF:{int(round(length)) if length >= 0 else -1},{e.title}")
        if e.start is not None:
            lines.append(f"#EXTVLCOPT:start-time={e.start:.2f}")
        if e.stop is not None:
            lines.append(f"#EXTVLCOPT:stop-time={e.stop:.2f}")
        lines.append(e.path)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
