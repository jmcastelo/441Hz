"""Songs grouped for browsing, by their tags: what the Songs panel, Timelines and the Library window list. No Qt here."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from .analysis.songmap import MISSING, split_genres


def _sort_name(name: str) -> str:
    """Names sorted the way people look them up: case-insensitive, without a leading "The "."""
    return re.sub(r"^the\s+", "", name.casefold())


def song_tree(by: str, tracks: dict, track_ids: Sequence[int],
              state_of: Callable[[int], tuple[int, str] | None] | None = None) -> list:
    """The songs grouped for browsing: [(group name, children), ...], where children are song ids
    or, for "artist_album", (album, song ids) groups in turn. Groups are in alphabetical order (decades
    and states in theirs), songs without the tag last; songs in an artist's albums by album year and
    track number. A song can be in several genres. `state_of(tid)`: (state, name) of the song's most
    common state, for "state". "list": [(None, song ids)]."""
    def track(tid):
        return tracks.get(int(tid))

    def label(tid):
        t = track(tid)
        return t.label.casefold() if t is not None else str(tid)

    def in_album(tid):
        t = track(tid)
        return (t.tracknumber or 0, (t.title or "").casefold()) if t is not None else (0, str(tid))

    ids = [int(t) for t in track_ids]
    if by == "list":
        return [(None, sorted(ids, key=label))]
    if by == "artist_album":
        out = []
        for artist, songs in song_tree("artist", tracks, ids):
            albums: dict[str, list[int]] = {}
            for tid in songs:
                t = track(tid)
                albums.setdefault(t.album if t is not None and t.album else MISSING["album"], []).append(tid)

            def year(item):
                name, songs = item
                years = [track(t).year for t in songs if track(t) is not None and track(t).year]
                return (name == MISSING["album"], min(years) if years else 9999, _sort_name(name))
            out.append((artist, [(name, sorted(songs, key=in_album)) for name, songs in sorted(albums.items(), key=year)]))
        return out
    groups: dict[str, list[int]] = {}
    spelling: dict[str, str] = {}
    order: dict[str, object] = {}
    missing: list[int] = []
    for tid in ids:
        t = track(tid)
        if by == "artist":
            keys = [t.artist] if t is not None and t.artist else []
        elif by == "album":
            keys = [t.album] if t is not None and t.album else []
        elif by == "genre":
            keys = split_genres(t.genre if t is not None else None)
        elif by == "decade":
            keys = [f"{t.year // 10 * 10}s"] if t is not None and t.year else []
        elif by == "state":
            found = state_of(tid) if state_of is not None else None
            keys = [found[1]] if found is not None else []
            if found is not None:
                order[found[1]] = found[0]
        else:
            raise ValueError(f"unknown grouping {by!r}")
        if not keys:
            missing.append(tid)
        for k in dict.fromkeys(keys):
            k = spelling.setdefault(k.casefold(), k)
            groups.setdefault(k, []).append(tid)
    key = (lambda name: order[name]) if by == "state" else (lambda name: name) if by == "decade" else _sort_name
    songs_key = in_album if by == "album" else label
    out = [(name, sorted(songs, key=songs_key)) for name, songs in sorted(groups.items(), key=lambda kv: key(kv[0]))]
    if missing:
        out.append((MISSING.get(by, "No sound state"), sorted(missing, key=label)))
    return out


__all__ = ["song_tree"]
