"""Per-frame analyses of songs, made in the background when a panel asks and kept for a while.

Shared by the panels that look closely at a song (Timelines, Meters): the first one to ask starts
the analysis (a second or more), all of them get `ready(track_id)`. Panels declare the songs they
show (`want`); those are never dropped, so a panel showing more songs than KEEP does not evict its own
analyses and ask for them again forever.

A walk plays pieces of songs: it asks for *excerpts* (`prefetch`), just the pieces' spans, a fraction
of a second each, while a panel follows the playing song (`follow`: the Meters). `at(track, t)` gives
whatever analysis covers a moment, the whole song's or an excerpt's. Timelines' walk mode asks for
every piece of the walk (`excerpts`): those are kept while it shows them.

The voice and the bass of a separated song are analysed too, after the mix, or its bass and the instruments that lead in it
(`analysis.lead`): `ready` comes a second time when they are there (`features.part_notes.add_part_frames`), so that nobody waits
for them who has no use for them.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..analysis.lead import SOLOISTS, who_leads
from ..features.frames import MARGIN, FrameFeatures, analyse_file
from ..features.part_notes import add_part_frames

KEEP = 6   # songs kept in memory besides those shown (a 4-minute song takes about 10 MB)
KEEP_EXCERPTS = 32   # excerpts kept (a 16-beat piece with its margins takes about 0.5 MB)
WANT_EXCERPTS = 240  # excerpts a panel may keep (a walk's latest pieces; about 120 MB at most)


def beat_seconds(emb, track_id: int) -> float:
    """A song's typical beat length in a space (the per-frame variations use it), 0.5 s if unknown."""
    if emb is None or track_id not in emb:
        return 0.5
    return float(np.median(emb.durations[emb.rows(track_id)]))


def _why(path: str, exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}" if Path(path).exists() else "its file is not there"


class FrameCache(QObject):
    ready = Signal(int)          # track id whose analysis is now available
    failed = Signal(int, str)    # track id, error message

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self._done: OrderedDict[int, FrameFeatures] = OrderedDict()
        self._pending: set[int] = set()
        self._wanted: dict[str, set[int]] = {}   # panel -> songs it shows (never dropped)
        self._failed: dict[int, str] = {}          # track id -> error (not tried again until `retry`)
        self._parts: OrderedDict[tuple, FrameFeatures] = OrderedDict()   # (track, start, end) -> excerpt
        self._parts_pending: set[tuple] = set()
        self._parts_failed: set[tuple] = set()
        self._following: set[str] = set()          # panels following the playing song per frame
        self._wanted_parts: dict[str, set[tuple]] = {}   # panel -> excerpts it shows (never dropped)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="frames")
        self._closed = False

    def get(self, track_id: int, beat_seconds: float = 0.5) -> FrameFeatures | None:
        """The analysis if ready; otherwise None, and it is started (`ready` follows)."""
        with self._lock:
            if track_id in self._done:
                self._done.move_to_end(track_id)
                return self._done[track_id]
            if track_id in self._pending or track_id in self._failed or self._closed:
                return None
            self._pending.add(track_id)
        track = self.project.tracks().get(track_id)
        if track is None:
            self._pending.discard(track_id)
            return None
        self._pool.submit(self._work, track_id, track.path, self.project.cfg, beat_seconds)
        return None

    def want(self, owner: str, track_ids) -> None:
        """The songs a panel shows now (replaces what it declared before)."""
        with self._lock:
            self._wanted[owner] = {int(t) for t in track_ids}
            self._trim()

    def _trim(self) -> None:
        wanted = set().union(*self._wanted.values()) if self._wanted else set()
        spare = [t for t in self._done if t not in wanted]      # oldest first
        for t in spare[:max(0, len(spare) - KEEP)]:
            del self._done[t]

    def follow(self, owner: str, on: bool) -> None:
        """A panel shows the playing song's per-frame analysis (the Meters, while visible)."""
        with self._lock:
            (self._following.add if on else self._following.discard)(owner)

    def at(self, track_id: int, t: float) -> FrameFeatures | None:
        """A finished analysis covering song time `t`: the whole song's, else an excerpt's."""
        with self._lock:
            if track_id in self._done:
                self._done.move_to_end(track_id)
                return self._done[track_id]
            for key, ff in reversed(self._parts.items()):
                if key[0] == track_id and ff.covers(t):
                    self._parts.move_to_end(key)
                    return ff
        return None

    def pending_at(self, track_id: int, t: float) -> bool:
        """An analysis that will cover song time `t` is under way."""
        with self._lock:
            return track_id in self._pending or any(
                k[0] == track_id and k[1] - MARGIN / 2 <= t <= k[2] + MARGIN / 2 for k in self._parts_pending)

    def excerpts(self, owner: str, spans, emb=None) -> dict[tuple, FrameFeatures]:
        """The analyses of these spans ((track, start, end) in song seconds) that are ready, by span:
        an excerpt covering it, or the whole song's; the others are started (`ready` follows each).
        They are kept while `owner` shows them (the spans of its last call, the latest
        `WANT_EXCERPTS`); no spans: none."""
        keys = [(int(t), float(a), float(b)) for t, a, b in spans]
        got, todo = {}, []
        with self._lock:
            self._wanted_parts[owner] = set(keys[-WANT_EXCERPTS:])
            if self._closed:
                return got
            for key in keys:
                tid = key[0]
                if tid in self._done:
                    got[key] = self._done[tid]
                    continue
                found = next((ff for k, ff in self._parts.items()
                              if k[0] == tid and k[1] <= key[1] and key[2] <= k[2]), None)
                if found is not None:
                    got[key] = found
                elif (key not in self._parts_pending and key not in self._parts_failed
                      and tid not in self._pending and tid not in self._failed):
                    self._parts_pending.add(key)
                    todo.append(key)
            self._trim_parts()
        self._submit_parts(todo, emb)
        return got

    def _trim_parts(self) -> None:
        wanted = set().union(*self._wanted_parts.values()) if self._wanted_parts else set()
        spare = [k for k in self._parts if k not in wanted]      # oldest first
        for k in spare[:max(0, len(spare) - KEEP_EXCERPTS)]:
            del self._parts[k]

    def _submit_parts(self, todo, emb) -> None:
        tracks = self.project.tracks() if todo else {}
        for key in todo:
            track = tracks.get(key[0])
            if track is None:
                with self._lock:
                    self._parts_pending.discard(key)
                continue
            self._pool.submit(self._work_part, key, track.path, self.project.cfg,
                              beat_seconds(emb, key[0]), self.project.store.frame_song(key[0]))

    def prefetch(self, spans, emb=None) -> None:
        """Pieces about to play ((track, start, end) in song seconds; a walk's current and next ones):
        their excerpts analysed now, so a panel following the playing song has them when they come
        in. Only while such a panel shows (nothing is done otherwise)."""
        with self._lock:
            if not self._following or self._closed:
                return
            todo = []
            for tid, a, b in spans:
                key = (int(tid), float(a), float(b))
                covered = int(tid) in self._done or int(tid) in self._pending or any(
                    k[0] == key[0] and k[1] <= key[1] and key[2] <= k[2]
                    for k in (*self._parts, *self._parts_pending))
                if not covered and key not in self._parts_failed:
                    self._parts_pending.add(key)
                    todo.append(key)
        self._submit_parts(todo, emb)

    def _add_parts(self, track_id: int, ff: FrameFeatures, cfg) -> None:
        """The bass of a separated song and who leads in it, the voice or instruments, after its analysis has been handed over."""
        parts = getattr(self.project, "parts", None)
        if self._closed or parts is None or not parts.exists(track_id):
            return
        try:
            song = self.project.store.load(track_id, groups=())
            leaders = who_leads(parts, track_id, cfg, song.times, song.durations)
            tune = ["voice"] if leaders is None else leaders.leading(*(ff.span or (0.0, np.inf)), song.times)
            add_part_frames(ff, parts, track_id, cfg, ("bass", *(name for name in tune if name not in SOLOISTS)))
        except Exception:  # noqa: BLE001 - removed meanwhile, or damaged: their lines stay per beat
            return
        if not self._closed:
            self.ready.emit(track_id)

    def retry(self) -> None:
        """The library has changed: what could not be analysed is tried again when asked for."""
        with self._lock:
            self._failed.clear()
            self._parts_failed.clear()

    def forget(self) -> None:
        """The parts of some songs have changed: what is not being analysed now is analysed again when asked for."""
        with self._lock:
            self._done.clear()
            self._parts.clear()
            self._parts_failed.clear()

    def _work_part(self, key: tuple, path: str, cfg, beat: float, song: dict) -> None:
        try:
            ff = analyse_file(path, cfg, float(np.clip(beat, 0.2, 2.0)), span=(key[1], key[2]), song=song)
        except Exception as exc:  # noqa: BLE001 - the whole song is then asked for
            with self._lock:
                self._parts_pending.discard(key)
                self._parts_failed.add(key)
            if not self._closed:
                self.failed.emit(key[0], _why(path, exc))
            return
        with self._lock:
            self._parts_pending.discard(key)
            self._parts[key] = ff
            self._trim_parts()
        if not self._closed:
            self.ready.emit(key[0])
        self._add_parts(key[0], ff, cfg)

    def pending(self, track_id: int) -> bool:
        return track_id in self._pending

    def error(self, track_id: int) -> str | None:
        """Why the analysis of a song failed, if it did."""
        return self._failed.get(track_id)

    def _work(self, track_id: int, path: str, cfg, beat_seconds: float) -> None:
        try:
            ff = analyse_file(path, cfg, float(np.clip(beat_seconds, 0.2, 2.0)))
        except Exception as exc:  # noqa: BLE001 - reported to the panels
            with self._lock:
                self._pending.discard(track_id)
                self._failed[track_id] = _why(path, exc)
            if not self._closed:
                self.failed.emit(track_id, _why(path, exc))
            return
        with self._lock:
            self._pending.discard(track_id)
            self._done[track_id] = ff
            self._trim()
        if not self._closed:
            self.ready.emit(track_id)
        self._add_parts(track_id, ff, cfg)

    def shutdown(self) -> None:
        """At quit: no more signals, wait briefly for running analyses."""
        self._closed = True
        self.blockSignals(True)
        self._pool.shutdown(wait=True, cancel_futures=True)
