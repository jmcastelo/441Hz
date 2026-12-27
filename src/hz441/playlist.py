"""Playlists: written as extended M3U (UTF-8), of songs or of passages, and read as M3U, PLS or XSPF.

Passages carry VLC's start/stop options, so VLC plays just the passage; other players ignore
those lines and play the whole song.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

PLAYLISTS = (".m3u", ".m3u8", ".pls", ".xspf")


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


# --- reading ---------------------------------------------------------------------------------------

def read_playlist(path: str | Path) -> list[Entry]:
    """What a playlist lists, by its ending. The paths are absolute, whether their files are there or not; what plays from a
    network keeps its address. Raises ValueError if it cannot be read."""
    path = Path(path)
    try:
        raw = path.read_bytes()
        read = {".pls": _pls, ".xspf": _xspf}.get(path.suffix.lower(), _m3u)
        entries = read(raw)
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"{path.name} could not be read: {exc}") from exc
    for e in entries:
        e.path = _absolute(e.path, path.parent)
    return entries


def _text(raw: bytes) -> str:
    """UTF-8, as most are; older ones are in the letters of Western Europe."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _absolute(name: str, folder: Path) -> str:
    """A path in a playlist, which may be an address (file:///…), relative to the playlist, or from Windows."""
    if name.lower().startswith("file:"):
        name = unquote(urlsplit(name).path)
        if re.match(r"/[A-Za-z]:", name):
            name = name[1:]
    elif re.match(r"[A-Za-z][A-Za-z0-9+.-]+://", name):
        return name
    if re.match(r"[A-Za-z]:[\\/]", name):               # from a computer with Windows: only its end can be of use here
        return name.replace("\\", "/")
    if "\\" in name and "/" not in name:
        name = name.replace("\\", "/")
    return os.path.normpath(folder / name)


def _seconds(text: str | None) -> float:
    try:
        return max(float(text or -1), -1.0)
    except ValueError:
        return -1.0


def _m3u(raw: bytes) -> list[Entry]:
    entries, said = [], Entry("", "")
    for line in map(str.strip, _text(raw).splitlines()):
        if line.startswith("#EXTINF:"):
            length, _, said.title = line[8:].partition(",")
            said.duration = _seconds(length.split()[0] if length.split() else None)
        elif option := re.match(r"#EXTVLCOPT:(start|stop)-time=(.*)", line):
            setattr(said, option[1], t if (t := _seconds(option[2])) >= 0 else None)
        elif line and not line.startswith("#"):
            said.path = line
            entries.append(said)
            said = Entry("", "")
    for e in entries:
        if e.start is not None:             # the length said is the passage's
            e.duration = -1.0
    return entries


def _pls(raw: bytes) -> list[Entry]:
    said: dict[int, Entry] = {}
    for line in _text(raw).splitlines():
        if m := re.match(r"\s*(File|Title|Length)(\d+)\s*=\s*(.*?)\s*$", line, re.IGNORECASE):
            entry = said.setdefault(int(m[2]), Entry("", ""))
            match m[1].lower():
                case "file": entry.path = m[3]
                case "title": entry.title = m[3]
                case "length": entry.duration = _seconds(m[3])
    return [said[n] for n in sorted(said) if said[n].path]


def _xspf(raw: bytes) -> list[Entry]:
    entries = []
    for track in ElementTree.fromstring(raw).findall(".//{*}track"):
        def text(name: str, track=track) -> str:
            return (track.findtext(f"{{*}}{name}") or "").strip()

        if where := text("location"):
            length = _seconds(text("duration"))
            entries.append(Entry(where if "://" in where or where.startswith("file:") else unquote(where),
                                 " - ".join(x for x in (text("creator"), text("title")) if x), length / 1000 if length >= 0 else -1.0))
    return entries


__all__ = ["PLAYLISTS", "Entry", "read_playlist", "write_m3u"]
