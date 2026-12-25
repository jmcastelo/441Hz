"""The herbarium's songs: which ones and how large (`HerbariumOptions`), and in which order (`SongOrder`)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..analysis.song_stats import STATS
from .controls import number
from .persist import remember
from .picker import PickerCombo
from .picture_data import PictureData
from .picture_options import Options
from .space_pool import SpacePool
from .state import AppState

LIBRARY_ORDERS = {"artist": "Artist and album", "year": "Year", "title": "Title", "duration": "Duration"}
PORTRAIT_ORDERS = {"loudness": "Loudness", "brightness": "Brightness", "register": "Register", "clarity": "Key clarity"}
RHYTHM_ORDERS = {"steadiness": "Groove steadiness", "level": "Drum level", "points": "Points a beat", "tempo": "Tempo",
                 "recurring": "Recurring rows"}
HARMONY_ORDERS = {"focus": "Key focus", "spread": "Key spread", "wandering": "Key wandering"}
SIZES = (80, 200)


class HerbariumOptions(Options):
    """All the songs of the space, the checked ones, an artist or an album (the chooser of Statistics and Walks; its space stays the
    toolbar's, so the pictures keep one scale)."""

    def __init__(self, state: AppState):
        super().__init__()
        self.chooser = SpacePool(state, "portraits", "the herbarium", self)
        self.songs = self.chooser.pool
        self.songs.setToolTip("The songs in the herbarium: all songs of the space, the checked ones, an artist or an album (type to "
                              "search)")
        self.order = PickerCombo()
        self.order.setToolTip("The herbarium's order (type to search)")
        for key, label in LIBRARY_ORDERS.items():
            self.order.add(label, key, ("Library",))
        for key, label in PORTRAIT_ORDERS.items():
            self.order.add(f"{label} (median)", key, ("Portrait measures",), label)
        for key, label in RHYTHM_ORDERS.items():
            self.order.add(label, f"rhythm.{key}", ("Rhythm",), label)
        for key, label in HARMONY_ORDERS.items():
            self.order.add(label, f"harmony.{key}", ("Harmony",), label)
        for st in STATS:
            self.order.add(f"{st.label} (song statistic)", f"songstat.{st.key}", ("Song statistics", st.group), st.label)
        remember(self.order, "portraits/order")
        self.size = number(*SIZES, "The size of the herbarium's pictures", step=20, suffix=" px", value=120, key="portraits/size")
        self.add(self.songs, "Songs:")
        self.add(self.order, "Order:")
        self.add(self.size, "Size:")
        self.tell(self.order, self.size, self.chooser)

    def refresh(self, picture: str, small: bool) -> None:
        for w in self.widgets:
            w.setVisible(small)


class SongOrder:
    """Puts songs in order: by their tags, a measure of the pictures or a song statistic. Those may have to be computed first, in a
    job of `jobs`; `ready` is called when they are."""

    def __init__(self, data: PictureData, jobs=None, ready: Callable[[], None] = lambda: None):
        self.data, self.state, self.jobs, self.ready = data, data.state, jobs, ready

    def songs(self, chosen: list[int] | None, key: str) -> list[int]:
        """The `chosen` songs of the space (None: all) in the order `key`; those without its value last."""
        emb = self.state.embedding
        if emb is None:
            return []
        ids = [int(t) for t in (emb.track_ids if chosen is None else chosen) if int(t) in emb]
        tracks = self.state.project.tracks()

        def text(tid, *fields):
            return tuple((getattr(tracks.get(tid), field, None) or "").lower() for field in fields)

        if key == "title":
            return sorted(ids, key=lambda t: text(t, "title"))
        if key == "artist":
            return sorted(ids, key=lambda t: (*text(t, "artist", "album"), getattr(tracks.get(t), "tracknumber", None) or 0,
                                              *text(t, "title")))
        values = self.values(ids, key)
        if values is None:
            return sorted(ids, key=lambda t: text(t, "artist", "album", "title"))
        known = np.isfinite(values)
        return [ids[i] for i in np.lexsort((np.where(known, values, 0.0), ~known))]

    def values(self, ids: list[int], key: str) -> np.ndarray | None:
        """The value each song is put in order by (NaN: none); None if they are not known yet."""
        group, _, name = key.rpartition(".")
        if group == "songstat":
            return self._statistic(ids, name)
        value = {"rhythm": self._rhythm, "harmony": self._harmony}.get(group, self._measure)
        return np.array([value(tid, name) for tid in ids], np.float64)

    def _measure(self, tid: int, name: str) -> float:
        """The year, the duration, or the median of a measure of the portrait over the beats that sound."""
        emb = self.state.embedding
        rows = emb.rows(tid)
        if name == "year":
            return getattr(self.state.project.tracks().get(tid), "year", None) or np.nan
        if name == "duration":
            return float(emb.durations[rows].sum())
        v = self.data.portrait(tid).clarity if name == "clarity" else emb.scalar(name)[rows]
        v = v[~emb.silent[rows]]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else np.nan

    def _rhythm(self, tid: int, name: str) -> float:
        """A measure of the wheel on the rhythm's own group, whatever Group and Turn are chosen."""
        if name == "recurring":
            return self.data.recurring_rows(tid)
        wheel = self.data.wheel(tid)
        return np.nan if wheel is None else float(getattr(wheel, name))

    def _harmony(self, tid: int, name: str) -> float:
        """A measure of the key path over 8 beats, whatever Path is chosen."""
        return float(getattr(self.data.key_path(tid)[0], name))

    def _statistic(self, ids: list[int], name: str) -> np.ndarray | None:
        emb = self.state.embedding
        stats = (self.state.song_stats(emb) if self.jobs is None
                 else self.state.song_stats_soon(emb, self.jobs, lambda _stats: self.ready()))
        if stats is None:
            return None
        column, known = stats.column(name), set(stats.track_ids.tolist())
        return np.array([float(column[stats.row(t)]) if t in known else np.nan for t in ids])
