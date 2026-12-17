"""The Portraits panel: the focused song as a portrait, or the songs of the space as a herbarium.

A portrait (`analysis.portrait`) draws a song round a circle, seven measures in their own visual
channels; the herbarium lays out the portraits of the songs of the current space (all, the checked
ones, an artist or an album) as a grid, in an order (artist and album, year, a measure, a song statistic), so songs, albums and artists compare at
a glance. Every portrait of a space is drawn on the same scale (the space's 5th and 95th
percentiles), so a quiet song looks quiet next to a loud one.

Portrait: a click on a beat plays it, a double-click plays on from there (as in the 3D view); a hand
marks the playhead while the song plays; repeats are drawn as chords once worked out (in the
background, 0.3 s). In a context space they are measured in its source space: a context space places
each beat by the states of the ±w beats around it, so neighbouring beats look alike, most recurrences
lie on the vertical lines that repeats leave out, and no return is long enough to count. Herbarium: a click focuses a song, a double-click plays it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QMessageBox, QPushButton, QSpinBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..analysis import portrait as P
from ..analysis.song_stats import STATS
from .flow_layout import FlowLayout, pair
from .persist import remember
from .picker import PickerCombo
from .portrait_view import HerbariumView, PortraitView
from .space_pool import SpacePool
from .state import AppState

VIEWS = {"portrait": "Portrait", "herbarium": "Herbarium"}
RIBBONS = {"hairy": "Hairy", "smooth": "Smooth"}
LIBRARY_ORDERS = {"artist": "Artist and album", "year": "Year", "title": "Title", "duration": "Duration"}
PORTRAIT_ORDERS = {"loudness": "Loudness", "brightness": "Brightness", "register": "Register",
                   "clarity": "Key clarity"}
SIZES = (80, 200)
CHORD_SONGS_KEPT = 64      # songs whose repeat chords are kept


class _Relay(QObject):
    """Brings the background thread's chords to the GUI thread."""
    chords = Signal(object, object)       # (key, ([Chord], source space name or ""))


class PortraitsPanel(QWidget):
    def __init__(self, state: AppState, jobs=None, parent=None):
        super().__init__(parent)
        self.state, self.jobs = state, jobs
        self._scales: P.Scales | None = None
        self._scales_of = None
        self._portraits: dict[tuple, P.Portrait] = {}
        self._chords: dict[tuple, tuple] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="portrait-chords")
        self._relay = _Relay(self)
        self._relay.chords.connect(self._on_chords)
        self._track = -1
        self._herbarium_dirty = True

        self.view_box = QComboBox()
        for key, label in VIEWS.items():
            self.view_box.addItem(label, key)
        self.view_box.setToolTip("Portrait: the focused song, large. Herbarium: every song of the space, "
                                 "small, in an order")
        remember(self.view_box, "portraits/view")
        self.ribbon = QComboBox()
        for key, label in RIBBONS.items():
            self.ribbon.addItem(label, key)
        self.ribbon.setToolTip("Hairy: every beat as it is (a leaping melody draws spikes). Smooth: the register's "
                               f"median over {P.SMOOTH_REGISTER} beats and the loudness's mean over "
                               f"{P.SMOOTH_LOUDNESS}, so the ribbon follows the sections")
        remember(self.ribbon, "portraits/ribbon")
        self.legend = QCheckBox("Legend")
        self.legend.setChecked(True)
        self.legend.setToolTip("Which measure each channel shows, and its scale (off: a clean picture)")
        remember(self.legend, "portraits/legend")
        self.save_button = QPushButton("Save image…")
        self.save_button.setToolTip("Save the portrait as a PNG image or an SVG drawing (by the file's extension)")
        self.order = PickerCombo()
        self.order.setToolTip("The herbarium's order (type to search)")
        for key, label in LIBRARY_ORDERS.items():
            self.order.add(label, key, ("Library",))
        for key, label in PORTRAIT_ORDERS.items():
            self.order.add(f"{label} (median)", key, ("Portrait measures",), label)
        for st in STATS:
            self.order.add(f"{st.label} (song statistic)", f"songstat.{st.key}", ("Song statistics", st.group),
                           st.label)
        remember(self.order, "portraits/order")
        self.size_box = QSpinBox()
        self.size_box.setRange(*SIZES)
        self.size_box.setSingleStep(20)
        self.size_box.setValue(120)
        self.size_box.setSuffix(" px")
        self.size_box.setToolTip("The herbarium's portraits' size")
        remember(self.size_box, "portraits/size")
        # The herbarium's songs: all of the space, the checked ones, an artist or an album (the chooser of
        # Statistics and Walks; its space stays the toolbar's, so the portraits keep one scale).
        self.songs = SpacePool(state, "portraits", "the herbarium", self)
        self.songs.pool.setToolTip("The songs in the herbarium: all songs of the space, the checked ones, an "
                                   "artist or an album (type to search)")

        controls = QWidget()
        row = FlowLayout(controls)
        row.setContentsMargins(4, 4, 4, 2)
        row.addWidget(pair("View:", self.view_box))
        row.addWidget(pair("Ribbon:", self.ribbon))
        self.songs_pair = pair("Songs:", self.songs.pool)
        self.order_pair = pair("Order:", self.order)
        self.size_pair = pair("Size:", self.size_box)
        for w in (self.legend, self.save_button, self.songs_pair, self.order_pair, self.size_pair):
            row.addWidget(w)

        self.portrait_view = PortraitView()
        self.portrait_view.set_legend(self.legend.isChecked())
        self.herbarium = HerbariumView()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.portrait_view)
        self.stack.addWidget(self.herbarium)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(controls)
        layout.addWidget(self.stack, 1)

        self.view_box.currentIndexChanged.connect(lambda _i: self._on_view())
        self.ribbon.currentIndexChanged.connect(lambda _i: self._on_ribbon())
        self.legend.toggled.connect(self.portrait_view.set_legend)
        self.save_button.clicked.connect(self._save)
        self.order.currentIndexChanged.connect(lambda _i: self._refill_herbarium())
        self.size_box.valueChanged.connect(lambda _v: self._refill_herbarium())
        self.songs.changed.connect(self._refill_herbarium)
        self.portrait_view.beatClicked.connect(
            lambda tid, t, d: self.state.request_excerpts([(tid, t, t + d)]))
        self.portrait_view.beatDoubleClicked.connect(self.state.request_seek)
        self.herbarium.songClicked.connect(self.state.set_focus)
        self.herbarium.songDoubleClicked.connect(lambda tid: self.state.request_seek(tid, 0.0))
        state.embeddingChanged.connect(lambda _e: self._on_space())
        state.focusChanged.connect(lambda _t: self._choose())
        state.shownChanged.connect(lambda _ids: self._choose())
        state.libraryChanged.connect(lambda: self._refill_herbarium())
        state.currentTrackChanged.connect(lambda _t: self._on_playing())
        state.positionChanged.connect(lambda _s: self._move_playhead())
        self._on_view()
        self._on_space()

    # --- helpers ---

    def mode(self) -> str:
        return self.view_box.currentData()

    def smooth(self) -> bool:
        return self.ribbon.currentData() == "smooth"

    def scales(self) -> P.Scales | None:
        emb = self.state.embedding
        if emb is None:
            return None
        if self._scales_of is not emb:
            self._scales, self._scales_of = P.scales(emb), emb
            self._portraits.clear()
        return self._scales

    def portrait(self, tid: int) -> P.Portrait | None:
        emb, sc = self.state.embedding, self.scales()
        if emb is None or sc is None or tid < 0 or tid not in emb:
            return None
        key = (tid, self.smooth())
        if key not in self._portraits:
            self._portraits[key] = P.song_portrait(emb, tid, sc, smooth=self.smooth())
        return self._portraits[key]

    # --- the portrait ---

    def _on_view(self) -> None:
        herbarium = self.mode() == "herbarium"
        self.stack.setCurrentWidget(self.herbarium if herbarium else self.portrait_view)
        for w in (self.legend, self.save_button):
            w.setVisible(not herbarium)
        for w in (self.songs_pair, self.order_pair, self.size_pair):
            w.setVisible(herbarium)
        if herbarium and self._herbarium_dirty:
            self._refill_herbarium()

    def _on_ribbon(self) -> None:
        self._track = -1
        self._choose()
        self._refill_herbarium()

    def _on_space(self) -> None:
        self._track = -1
        self._chords.clear()
        self._choose()
        self._refill_herbarium()

    def _choose(self) -> None:
        tid = self.state.focused_song()
        if tid == self._track:
            return
        self._track = tid
        emb = self.state.embedding
        pt = self.portrait(tid)
        if pt is None:
            msg = "No space loaded" if emb is None else "No song: click one in Songs"
            self.portrait_view.set_portrait(None, None, message=msg)
        else:
            self.portrait_view.set_portrait(pt, self.scales(), self.state.label(tid))
            self._ask_chords(tid)
        self._move_playhead()
        self._mark()

    def _chord_space(self, tid: int):
        """(space, its name if not the current one) to measure the song's repeats in: a context space's
        source (the same beats, placed by their own sound), else the current space."""
        emb = self.state.embedding
        source = (self.state.project.space_info(emb.name, self.state.sel).get("context") or {}).get("source")
        if source and source in self.state.space_names():
            try:
                src = self.state.get_embedding(source)
            except Exception:  # noqa: BLE001 - an unreadable source: the context space itself
                return emb, ""
            if tid in src and src.rows(tid).stop - src.rows(tid).start == emb.rows(tid).stop - emb.rows(tid).start:
                return src, source
        return emb, ""

    def _ask_chords(self, tid: int) -> None:
        emb = self.state.embedding
        key = (id(emb), tid)
        if key in self._chords:
            self.portrait_view.set_chords(*self._chords[key])
            return
        relay = self._relay
        space, source = self._chord_space(tid)

        def work():
            try:
                chords = P.repeat_chords(space, tid)
            except Exception:  # noqa: BLE001 - a song the recurrence cannot measure: no chords
                chords = []
            relay.chords.emit(key, (chords, source))

        self._pool.submit(work)

    def _on_chords(self, key, chords) -> None:
        self._chords[key] = chords                  # ([Chord], the space they were measured in, if not current)
        while len(self._chords) > CHORD_SONGS_KEPT:
            self._chords.pop(next(iter(self._chords)))
        if key == (id(self.state.embedding), self._track):
            self.portrait_view.set_chords(*chords)

    def _move_playhead(self) -> None:
        playing = self.state.current_track
        self.portrait_view.set_playhead(self.state.position if playing >= 0 and playing == self._track else None)

    def _on_playing(self) -> None:
        self._move_playhead()
        self._mark()

    def _mark(self) -> None:
        self.herbarium.set_marks(self._track, self.state.current_track)

    def _save(self) -> None:
        pt = self.portrait_view.portrait
        if pt is None:
            return
        name = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in self.state.label(pt.track_id)).strip()
        start = str(Path(QSettings().value("portraits/dir", str(Path.home()))) / f"{name or 'portrait'}.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save portrait", start, "PNG image (*.png);;SVG drawing (*.svg)")
        if not path:
            return
        if not path.lower().endswith((".png", ".svg", ".jpg", ".jpeg")):
            path += ".png"
        try:
            self.portrait_view.save(path)
        except OSError as exc:
            QMessageBox.warning(self, "Save portrait", str(exc))
            return
        QSettings().setValue("portraits/dir", str(Path(path).parent))

    # --- the herbarium ---

    def order_values(self, ids: list[int], key: str) -> np.ndarray | None:
        """The value each song is ordered by (NaN: last), or None when not known yet (song statistics
        being computed)."""
        emb = self.state.embedding
        if key in PORTRAIT_ORDERS:
            out = []
            for tid in ids:
                sl = emb.rows(tid)
                audible = ~emb.silent[sl]
                if key == "clarity":
                    pt = self.portrait(tid)
                    v = pt.clarity[audible] if pt is not None else np.zeros(0)
                else:
                    v = emb.scalar(key)[sl][audible]
                v = v[np.isfinite(v)]
                out.append(float(np.median(v)) if len(v) else np.nan)
            return np.array(out)
        if key.startswith("songstat."):
            stats = (self.state.song_stats_soon(emb, self.jobs, lambda _s: self._refill_herbarium())
                     if self.jobs is not None else self.state.song_stats(emb))
            if stats is None:
                return None
            col = stats.column(key[9:])
            return np.array([float(col[stats.row(t)]) if t in set(stats.track_ids.tolist()) else np.nan for t in ids])
        tracks = self.state.project.tracks()
        if key == "year":
            return np.array([float(tracks[t].year) if t in tracks and tracks[t].year else np.nan for t in ids])
        if key == "duration":
            return np.array([float(emb.durations[emb.rows(t)].sum()) for t in ids])
        return None

    def ordered(self) -> list[int]:
        emb = self.state.embedding
        if emb is None:
            return []
        chosen = self.songs.pool_ids()
        ids = [int(t) for t in emb.track_ids] if chosen is None else [int(t) for t in chosen if int(t) in emb]
        tracks = self.state.project.tracks()

        def text(t, *fields):
            tr = tracks.get(t)
            return tuple(((getattr(tr, f) or "") if tr is not None else "").lower() for f in fields)

        key = self.order.currentData() or "artist"
        if key == "artist":
            return sorted(ids, key=lambda t: (*text(t, "artist", "album"),
                                              (tracks[t].tracknumber or 0) if t in tracks else 0, *text(t, "title")))
        if key == "title":
            return sorted(ids, key=lambda t: text(t, "title"))
        values = self.order_values(ids, key)
        if values is None:
            return sorted(ids, key=lambda t: text(t, "artist", "album", "title"))
        order = sorted(range(len(ids)), key=lambda i: (not np.isfinite(values[i]), values[i] if np.isfinite(values[i]) else 0))
        return [ids[i] for i in order]

    def _refill_herbarium(self) -> None:
        if self.mode() != "herbarium":
            self._herbarium_dirty = True
            return
        self._herbarium_dirty = False
        songs = [(t, self.state.label(t)) for t in self.ordered()]
        self.herbarium.set_songs(songs, self.portrait, self.size_box.value())
        self._mark()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
