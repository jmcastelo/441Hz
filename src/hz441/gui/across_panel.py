"""Across songs: passages that sound alike, two songs side by side, songs that use the same sounds.

* Similar passages: the passages anywhere in the library closest to the playing moment (or to
  a chosen one). Click one to hear it; A/B flips between the source and the match at the same
  relative offset. Matches are marked in the 3D view. Closest in sound, or, where their chords are known, in
  their sequence of chords, whatever the key.
* Compare two songs: their cross-similarity with the dynamic-time-warping alignment path.
  Click plays song A at that time, Ctrl+click plays song B; "Jump to aligned" switches to the
  matching moment of the other song.
* Similar songs: songs whose sound-state usage is closest to the current one.

Index building and alignments run in background threads; the GUI never waits for them.
"""

from __future__ import annotations

import threading

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QSpinBox, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..analysis.align import Alignment, align
from ..analysis.neighbors import Match, PassageIndex
from ..analysis.same_chords import GOOD, LENGTH, ChordIndex, ChordMatch, Found
from ..analysis.similarity import time_grid
from ..analysis.states import similar_songs, state_histograms
from ..playlist import Entry, write_m3u
from ..audition import MAX_DECKS, DeckSpec, typical_moment
from .colorbar import attach, image_bar, set_levels
from .flow_layout import wrap_row
from .library_panel import song_tree
from .picker import PickerCombo
from .plot_style import frame, limit
from .persist import remember
from .state import AppState

BG = "#121216"
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
ALIGNED = pg.mkPen("#3dd6d0", width=1.5, style=Qt.PenStyle.DashLine)
GRID_BINS = 800        # resolution of the cross-similarity image
FOLLOW_STEP = 2.0      # follow playback: search again after moving this many seconds


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(max(seconds, 0)), 60)
    return f"{m}:{s:02d}"


class _Background(QObject):
    """Runs a function in a thread and hands its result back on the GUI thread."""
    done = Signal(object, object)   # token, result (or the exception it raised)

    def run(self, token, fn) -> None:
        def work():
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001 - reported in the panel
                result = exc
            self.done.emit(token, result)

        threading.Thread(target=work, daemon=True).start()


def _tree(headers: list[str]) -> QTreeWidget:
    tree = QTreeWidget()
    tree.setHeaderLabels(headers)
    tree.setRootIsDecorated(False)
    tree.setAlternatingRowColors(True)
    tree.setUniformRowHeights(True)
    tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    tree.header().setStretchLastSection(False)
    for i in range(1, len(headers)):
        tree.header().setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
    return tree


PASSAGE_SECONDS = 20.0   # length of a passage in a saved playlist


def _song_length(state: AppState, tid: int) -> float:
    emb = state.embedding
    last = emb.rows(tid).stop - 1
    return float(emb.times[last] + emb.durations[last])


def _save_playlist(parent: QWidget, state: AppState, suggested: str, items: list[tuple[int, float | None]]) -> None:
    """Ask for a file and write (track, passage start or None for the whole song) as an M3U playlist."""
    if not items:
        return
    path, _ = QFileDialog.getSaveFileName(parent, "Save playlist", suggested, "Playlists (*.m3u8 *.m3u)")
    if not path:
        return
    tracks = state.project.tracks()
    entries = []
    for tid, start in items:
        tr = tracks.get(tid)
        if tr is None:
            continue
        length = _song_length(state, tid)
        if start is None:
            entries.append(Entry(tr.path, tr.label, length))
        else:
            begin = max(0.0, start - 2.0)
            entries.append(Entry(tr.path, f"{tr.label} @ {_fmt_time(start)}", length, begin,
                                 min(length, begin + PASSAGE_SECONDS)))
    write_m3u(path, entries)


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color: gray;")
    label.setWordWrap(True)
    return label


class AcrossPanel(QTabWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.passages = PassagesTab(state)
        self.compare = CompareTab(state)
        self.songs = SongsTab(state)
        self.addTab(self.passages, "Similar passages")
        self.addTab(self.compare, "Compare two songs")
        self.addTab(self.songs, "Similar songs")
        remember(self, "across/tab")
        self.passages.compareRequested.connect(self._compare)
        self.songs.compareRequested.connect(self._compare)

    def _compare(self, a: int, b: int) -> None:
        self.compare.set_tracks(a, b)
        self.setCurrentWidget(self.compare)


# --- similar passages -------------------------------------------------------------------------


HINTS = {
    "sound": "Passages of about 4 beats are compared in the current space's first 12 components. Click a match to hear it.",
    "chords": f"Passages of {LENGTH} beats are compared by their chords, in any key. Click a match to "
              "hear it.",
}
SONG, AT, DISTANCE, AGREEMENT, KEY, CHORDS = range(6)       # columns
WEAK = QColor("#777777")


class PassagesTab(QWidget):
    compareRequested = Signal(int, int)

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.index: PassageIndex | None = None
        self._building: str | None = None
        self.source: tuple[int, float] | None = None    # (track, time) the matches were found for
        self.matches: list[Match] | list[ChordMatch] = []
        self.chords: ChordIndex | None = None           # made when first asked for
        self._source_song = -1
        self._asked = 0                                 # the last thing asked of `_chords_bg`: older answers are dropped
        self._chords_bg = _Background(self)
        self._chords_bg.done.connect(self._chords_ready)
        self._last_query: tuple[int, float] | None = None
        self._bg = _Background(self)
        self._bg.done.connect(self._index_ready)

        self.by = QComboBox()
        self.by.addItem("By sound", "sound")
        self.by.addItem("By chords", "chords")
        self.by.setToolTip("By sound: what sounds most like it, in the current space.\nBy chords: what goes through the same "
                           "chords, in any key and with any sound; for songs whose chords have been heard (Music menu), or "
                           "that are separated into parts.")
        remember(self.by, "across/passages_by")
        self.by.currentIndexChanged.connect(lambda _i: self._by_changed())
        self.follow = QCheckBox("Follow playback", checked=True)
        self.follow.setToolTip("Search again as the song plays. Auditioning a match pauses this.")
        self.follow.toggled.connect(lambda on: on and self.search())
        self.here = QPushButton("Search here")
        self.here.setToolTip("Find passages like the moment playing now")
        self.here.clicked.connect(self.search)
        self.k = QSpinBox(prefix="Show ", minimum=3, maximum=100, value=15)
        self.per_track = QSpinBox(prefix="Max ", suffix=" per song", minimum=1, maximum=20, value=2)
        self.same_song = QCheckBox("Same song too")
        self.same_song.setToolTip("Also list passages from the source song (at least 8 s away)")
        remember(self.k, "across/passages_shown")
        remember(self.per_track, "across/per_song")
        remember(self.same_song, "across/same_song")
        for w in (self.k, self.per_track, self.same_song):
            (w.valueChanged if isinstance(w, QSpinBox) else w.toggled).connect(lambda *_: self.search())
        top = wrap_row(self.by, self.follow, self.here, self.k, self.per_track, self.same_song)

        self.caption = QLabel("Play a song to find passages that sound like it")
        self.caption.setWordWrap(True)
        self.list = _tree(["Song", "At", "Distance", "Agreement", "Key", "Chords"])
        self.list.header().setSectionResizeMode(CHORDS, QHeaderView.ResizeMode.Stretch)
        head = self.list.headerItem()
        head.setToolTip(AGREEMENT, "How likely both passages have the same chord at a beat, every chord counting the same")
        head.setToolTip(KEY, "How many semitones higher (+) or lower (−) it is than the source")
        head.setToolTip(CHORDS, "Its chords, moved to the source's key")
        self.list.itemClicked.connect(lambda item, _c: self._audition(item))
        self.list.currentItemChanged.connect(lambda *_: self._update_buttons())

        self.ab = QPushButton("A/B")
        self.ab.setToolTip("Switch between the source and the selected match, keeping the offset (shortcut: B)")
        self.ab.setShortcut("B")
        self.ab.clicked.connect(self.toggle_ab)
        self.back = QPushButton("Back to source")
        self.back.clicked.connect(lambda: self.source and self.state.request_seek(*self.source))
        self.compare = QPushButton("Compare")
        self.compare.setToolTip("Compare the two songs (the source's and the selected match's) in the next tab")
        self.compare.clicked.connect(self._compare)
        self.save = QPushButton("Save playlist…")
        self.save.setToolTip("The source and its matches as an M3U playlist; VLC plays just the passages")
        self.save.clicked.connect(self._save)
        self.decks = QPushButton("Send to decks")
        self.decks.setToolTip(f"The source and the first {MAX_DECKS - 1} matches on the Audition decks, "
                              "to switch between them by ear")
        self.decks.clicked.connect(self._to_decks)
        bottom = wrap_row(self.ab, self.back, self.compare, self.decks, self.save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(top)
        layout.addWidget(self.caption)
        layout.addWidget(self.list, 1)
        layout.addWidget(bottom)
        self.hint = _hint("")
        layout.addWidget(self.hint)

        self._timer = QTimer(self, singleShot=True, interval=250)   # at most 4 searches a second
        self._timer.timeout.connect(self._follow_tick)
        state.embeddingChanged.connect(self._on_embedding)
        state.positionChanged.connect(lambda _s: self.follow.isChecked() and not self._timer.isActive()
                                      and self._timer.start())
        state.currentTrackChanged.connect(lambda _t: self.follow.isChecked() and self._timer.start())
        state.partsChanged.connect(self._forget_chords)
        state.partNotesRead.connect(self._forget_chords)
        state.chordsHeard.connect(self._forget_chords)
        self._dress()
        self._update_buttons()

    def _by_chords(self) -> bool:
        return self.by.currentData() == "chords"

    def _dress(self) -> None:
        """The columns and the hint of the way of searching."""
        for column in (DISTANCE, AGREEMENT, KEY, CHORDS):
            self.list.setColumnHidden(column, (column == DISTANCE) == self._by_chords())
        self.hint.setText(HINTS[self.by.currentData()])

    def _clear(self) -> None:
        self.matches, self.source, self._last_query = [], None, None
        self.list.clear()
        self._update_buttons()

    def _by_changed(self) -> None:
        self._dress()
        self._asked += 1
        self._clear()
        if self._by_chords() and self.chords is None:
            self._index_chords()
        elif not self._by_chords() and self._building:
            self.caption.setText(f"Indexing passages of space '{self._building}'…")
        else:
            self.caption.setText("Play a song to find passages like it")
            self.search()

    # --- index ------------------------------------------------------------------------

    def _on_embedding(self, emb) -> None:
        self.index = None
        self._clear()
        self._building = emb.name
        self.caption.setText(f"Indexing passages of space '{emb.name}'…")
        self._bg.run(emb.name, lambda: PassageIndex(emb))
        self._forget_chords()                           # (other songs, perhaps; their chords are kept)

    def _index_ready(self, name: str, result) -> None:
        if self.state.embedding is None or name != self.state.embedding.name:
            return   # a newer space was loaded meanwhile
        self._building = None
        if self._by_chords():
            self.index = None if isinstance(result, Exception) else result
            return
        if isinstance(result, Exception):
            self.caption.setText(f"Could not index passages: {result}")
            return
        self.index = result
        self.caption.setText(f"{len(result.rows):,} passages indexed. Play a song, or press Search here.")
        self.search()

    def _forget_chords(self) -> None:
        self.chords = None
        self._asked += 1
        if self._by_chords():
            self._index_chords()

    def _index_chords(self) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        self._asked += 1
        self._clear()
        self.caption.setText("Reading the chords of the songs…")
        ids = [int(t) for t in emb.track_ids]
        self._chords_bg.run(self._asked, lambda: self.state.project.chords.index(ids))

    def _chords_ready(self, asked: int, result) -> None:
        """An index, or what a search found."""
        if asked != self._asked or not self._by_chords():
            return      # something else was asked for meanwhile
        if isinstance(result, Exception):
            self.caption.setText(f"Could not search by chords: {result}")
        elif isinstance(result, ChordIndex):
            self.chords = result
            n = len(result.track_ids)
            self.caption.setText(f"The chords of {n:,} song{'s' * (n != 1)} are known. Play one, or press Search here." if n else
                                 "The chords of no song of this space are known: Music → Hear the chords…")
            self.search()
        else:
            self._show_found(result)

    # --- searching --------------------------------------------------------------------

    def _follow_tick(self) -> None:
        tid, pos = self.state.current_track, self.state.position
        if self._last_query is None or self._last_query[0] != tid or abs(self._last_query[1] - pos) >= FOLLOW_STEP:
            self.search()

    def search(self) -> None:
        emb, tid = self.state.embedding, self.state.current_track
        if emb is None or tid < 0 or tid not in emb:
            return
        if self._by_chords():
            self._search_chords(tid)
            return
        if self.index is None:
            return
        pos = self.state.position
        self._last_query = (tid, pos)
        matches = self.index.query(tid, pos, k=self.k.value(), other_tracks_only=not self.same_song.isChecked(),
                                   max_per_track=self.per_track.value())
        start = float(emb.times[emb.segment_at(tid, pos)])
        self.source, self.matches = (tid, start), matches
        self.caption.setText(f"Like <b>{self.state.label(tid)}</b> at {_fmt_time(start)}:")
        self.list.clear()
        for m in matches:
            item = QTreeWidgetItem([self.state.label(m.track_id), _fmt_time(m.time), f"{m.distance:.2f}"])
            item.setForeground(0, self.state.color(m.track_id))
            item.setToolTip(0, self.state.label(m.track_id))
            self.list.addTopLevelItem(item)
        self.state.set_markers((emb.segment_at(tid, pos), [m.row for m in matches]))
        self._update_buttons()

    def _search_chords(self, tid: int) -> None:
        index = self.chords
        if index is None or not len(index.track_ids):
            return
        self._asked += 1
        self._last_query = (tid, pos := self.state.position)
        if tid not in index:
            self._clear()
            self._last_query = (tid, pos)
            project = self.state.project
            known = project.heard.written(tid, "btc") or project.parts.notes_written(tid, project.cfg.key)
            self.caption.setText(f"<b>{self.state.label(tid)}</b> " + (
                "is too short to be compared." if known else
                "waits for the notes of its parts to be read: its chords are not known yet." if project.parts.exists(tid) else
                "has no chords yet: Music → Hear the chords…"))
            self.state.set_markers(None)
            return
        k, others, per_song = self.k.value(), not self.same_song.isChecked(), self.per_track.value()
        self._source_song = tid
        self._chords_bg.run(self._asked, lambda: index.query(tid, pos, k, others, max_per_track=per_song))

    def _show_found(self, found: Found) -> None:
        emb, tid = self.state.embedding, self._source_song
        self.source, self.matches = (tid, found.time), found.matches
        where = f"<b>{self.state.label(tid)}</b> at {_fmt_time(found.time)}"
        if " " not in found.chords:             # one chord, or none
            self.caption.setText(f"{where}: {found.chords + ' all along' if found.chords else 'no chord'}. There is no sequence "
                                 "to look for.")
        else:
            n = found.songs
            self.caption.setText(f"Chords like {where}: <b>{found.chords}</b><br>{f'{n:,}' if n else 'No'} other "
                                 f"song{'s' * (n != 1)} with an agreement of {100 * GOOD:.0f} % or more")
        self.list.clear()
        for m in found.matches:
            item = QTreeWidgetItem([self.state.label(m.track_id), _fmt_time(m.time), "", f"{100 * m.agreement:.0f} %",
                                    f"{m.up:+d}".replace("-", "−") if m.up else "same", m.chords])
            item.setForeground(SONG, self.state.color(m.track_id))
            if m.agreement < GOOD:
                for column in range(self.list.columnCount()):
                    item.setForeground(column, WEAK)
            item.setToolTip(SONG, self.state.label(m.track_id))
            item.setToolTip(CHORDS, m.chords)
            self.list.addTopLevelItem(item)
        self.state.set_markers((emb.segment_at(tid, found.time), [emb.segment_at(m.track_id, m.time) for m in found.matches]))
        self._update_buttons()

    # --- auditioning ------------------------------------------------------------------

    def _selected(self) -> Match | ChordMatch | None:
        i = self.list.indexOfTopLevelItem(self.list.currentItem()) if self.list.currentItem() else -1
        return self.matches[i] if 0 <= i < len(self.matches) else None

    def _update_buttons(self) -> None:
        has = self._selected() is not None
        self.ab.setEnabled(has)
        self.compare.setEnabled(has)
        self.back.setEnabled(self.source is not None)
        self.save.setEnabled(bool(self.matches))
        self.decks.setEnabled(bool(self.matches))

    def _to_decks(self) -> None:
        if self.source is not None:
            self.follow.setChecked(False)
            self.state.send_to_decks([DeckSpec(*self.source)] + [DeckSpec(m.track_id, m.time)
                                                                  for m in self.matches[:MAX_DECKS - 1]],
                                     replace=True)

    def _save(self) -> None:
        if self.source is None:
            return
        tid, t = self.source
        name = f"like {self.state.label(tid)} {_fmt_time(t).replace(':', '.')}.m3u8".replace("/", "-")
        _save_playlist(self, self.state, name, [self.source] + [(m.track_id, m.time) for m in self.matches])

    def _audition(self, item: QTreeWidgetItem) -> None:
        m = self._selected()
        if m is None:
            return
        self.follow.setChecked(False)   # otherwise the match would become the new source
        self.state.request_seek(m.track_id, m.time)

    def toggle_ab(self) -> None:
        m = self._selected()
        if m is None or self.source is None:
            return
        self.follow.setChecked(False)
        src_track, src_time = self.source
        cur, pos = self.state.current_track, self.state.position
        if cur == m.track_id and (cur != src_track or abs(pos - m.time) < abs(pos - src_time)):
            self.state.request_seek(src_track, max(0.0, src_time + pos - m.time))
        else:
            offset = pos - src_time if cur == src_track else 0.0
            self.state.request_seek(m.track_id, max(0.0, m.time + offset))

    def _compare(self) -> None:
        m = self._selected()
        if m is not None and self.source is not None:
            self.compareRequested.emit(self.source[0], m.track_id)


# --- compare two songs ------------------------------------------------------------------------


class CompareTab(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.alignment: Alignment | None = None
        self.durations = (0.0, 0.0)
        self._cache: dict[tuple[str, int, int], Alignment] = {}
        self._bg = _Background(self)
        self._bg.done.connect(self._aligned)

        self.box_a, self.box_b = PickerCombo(), PickerCombo()
        for box in (self.box_a, self.box_b):
            box.setToolTip("Type to search; songs grouped by artist and album, the checked and playing "
                           "ones first")
            box.set_shortcuts(self._shortcuts)
            box.currentIndexChanged.connect(lambda _i: self._compute())
        focus_a, focus_b = QPushButton("Focused"), QPushButton("Focused")
        focus_a.setToolTip("Set song A to the focused song (click one in Songs, a 3D view or the Map)")
        focus_b.setToolTip("Set song B to the focused song (click one in Songs, a 3D view or the Map)")
        focus_a.clicked.connect(lambda: self._use_focused(0))
        focus_b.clicked.connect(lambda: self._use_focused(1))
        swap = QPushButton("⇄")
        swap.setToolTip("Swap A and B")
        swap.setFixedWidth(32)
        swap.clicked.connect(lambda: self.set_tracks(self.box_b.currentData(), self.box_a.currentData()))
        self.use_current = QPushButton("A = playing")
        self.use_current.setToolTip("Set song A to the song playing now")
        self.use_current.clicked.connect(self._use_current)
        top = wrap_row([QLabel("A:"), self.box_a, focus_a], swap, [QLabel("B:"), self.box_b, focus_b],
                       self.use_current)

        self.plot = pg.PlotWidget(background=BG)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.invertY(True)
        self.plot.setLabel("bottom", "song A (s)")
        self.plot.setLabel("left", "song B (s)")
        frame(self.plot)
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.bar = image_bar("inferno", "similarity (cosine)")
        attach(self.bar, self.image, self.plot.getPlotItem())
        self.path = self.plot.plot(pen=pg.mkPen("#3dd6d0", width=1.5))
        self.line_a = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
        self.line_b = pg.InfiniteLine(angle=0, pen=PLAYHEAD)
        self.aligned_a = pg.InfiniteLine(angle=90, pen=ALIGNED)
        self.aligned_b = pg.InfiniteLine(angle=0, pen=ALIGNED)
        for line in (self.line_a, self.line_b, self.aligned_a, self.aligned_b):
            line.setVisible(False)
            self.plot.addItem(line)
        self.plot.scene().sigMouseClicked.connect(self._click)

        self.jump = QPushButton("Jump to aligned")
        self.jump.setToolTip("Play the matching moment of the other song, following the alignment path "
                             "(shortcut: J)")
        self.jump.setShortcut("J")
        self.jump.clicked.connect(self.jump_aligned)
        self.show_path = QCheckBox("Alignment path", checked=True)
        remember(self.show_path, "across/alignment_path")
        self.show_path.toggled.connect(self.path.setVisible)
        self.path.setVisible(self.show_path.isChecked())
        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        self.info.setWordWrap(True)          # long verdicts wrap rather than widen the panel
        self.decks = QPushButton("Send to decks")
        self.decks.setToolTip("A and B on the Audition decks, aligned: switching between them jumps to the "
                              "matching moment (A from where it plays, or from the start of the path)")
        self.decks.clicked.connect(self._to_decks)
        self.decks.setEnabled(False)
        bottom = wrap_row(self.jump, self.decks, self.show_path, self.info)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(top)
        layout.addWidget(self.plot, 1)
        layout.addWidget(bottom)
        layout.addWidget(_hint("Bright = the two moments sound alike in the current space. Diagonal streaks "
                               "are passages repeated in both songs. Click plays A there, Ctrl+click plays B."))

        state.embeddingChanged.connect(self._on_embedding)
        state.positionChanged.connect(self._move_playhead)
        state.currentTrackChanged.connect(lambda _t: self._move_playhead(self.state.position))

    # --- choosing songs ---------------------------------------------------------------

    def _on_embedding(self, emb) -> None:
        self._cache.clear()
        a, b = self.box_a.currentData(), self.box_b.currentData()
        tracks = self.state.project.tracks()
        entries = []                                # (song, path, label) by artist, album and track
        for artist, albums in song_tree("artist_album", tracks, [int(t) for t in emb.track_ids]):
            for album, songs in albums:
                for t in songs:
                    tr = tracks.get(t)
                    title = (tr.title or self.state.label(t)) if tr is not None else self.state.label(t)
                    number = f"{tr.tracknumber:02d}  " if tr is not None and tr.tracknumber else ""
                    entries.append((t, (artist, album), number + title))
        ids = [t for t, _, _ in entries]
        for box in (self.box_a, self.box_b):
            box.blockSignals(True)
            box.clear()
            for t, path, label in entries:
                box.add(self.state.label(t), t, path, label)
            box.blockSignals(False)
        if a is None or a not in emb or b is None or b not in emb:
            a = ids[0] if ids else None
            b = ids[1] if len(ids) > 1 else a
        self.set_tracks(a, b)

    def set_tracks(self, a: int | None, b: int | None) -> None:
        for box, t in ((self.box_a, a), (self.box_b, b)):
            box.blockSignals(True)
            i = box.findData(t)
            if i >= 0:
                box.setCurrentIndex(i)
            box.blockSignals(False)
        self._compute()

    def _shortcuts(self) -> list[tuple[str, list]]:
        """Shown first when a song list opens: the playing, focused and checked songs."""
        out = []
        now = [t for t in (self.state.current_track, self.state.focus) if t is not None and t >= 0]
        if now:
            out.append(("Playing and focused", list(dict.fromkeys(now))))
        if self.state.shown:
            out.append(("Checked songs", list(self.state.shown)))
        return out

    def _use_focused(self, side: int) -> None:
        tid = self.state.focus
        if tid is None or tid < 0:
            return
        a, b = self.box_a.currentData(), self.box_b.currentData()
        if side == 0:
            self.set_tracks(tid, a if b == tid else b)
        else:
            self.set_tracks(b if a == tid else a, tid)

    def _use_current(self) -> None:
        cur = self.state.current_track
        if cur >= 0:
            b = self.box_b.currentData()
            self.set_tracks(cur, self.box_a.currentData() if b == cur else b)

    def _pair(self) -> tuple[int, int] | None:
        a, b = self.box_a.currentData(), self.box_b.currentData()
        return None if a is None or b is None else (int(a), int(b))

    # --- alignment --------------------------------------------------------------------

    def _compute(self) -> None:
        emb, pair = self.state.embedding, self._pair()
        if emb is None or pair is None:
            return
        a, b = pair
        rows_a, rows_b = emb.rows(a), emb.rows(b)
        self.durations = (float(emb.times[rows_a.stop - 1] + emb.durations[rows_a.stop - 1]),
                          float(emb.times[rows_b.stop - 1] + emb.durations[rows_b.stop - 1]))
        key = (emb.name, a, b)
        if key in self._cache:
            self._show(self._cache[key])
            return
        self.alignment = None
        self.decks.setEnabled(False)
        self.info.setText("Aligning…")
        x, tx = emb.coords[rows_a], emb.times[rows_a]
        y, ty = emb.coords[rows_b], emb.times[rows_b]
        self._bg.run(key, lambda: align(x, tx, y, ty))

    def _aligned(self, key, result) -> None:
        if isinstance(result, Exception):
            self.info.setText(f"Could not align: {result}")
            return
        self._cache[key] = result
        emb = self.state.embedding
        if emb is not None and key == (emb.name, *(self._pair() or (None, None))):
            self._show(result)

    def _show(self, al: Alignment) -> None:
        self.alignment = al
        self.decks.setEnabled(True)
        da, db = self.durations
        ia, _ = time_grid(al.times_a, da, GRID_BINS)
        ib, _ = time_grid(al.times_b, db, GRID_BINS)
        img = al.similarity[np.ix_(ia, ib)]
        levels = tuple(np.percentile(img, [35, 99.7]))       # contrast among the closer pairs
        self.image.setImage(img, levels=levels)
        set_levels(self.bar, *levels)
        self.image.setRect(0, 0, da, db)
        self.path.setData(al.path_a, al.path_b)
        limit(self.plot, (0, da), (0, db))
        self.plot.setRange(xRange=(0, da), yRange=(0, db), padding=0)
        kind = "B found inside A" if al.subsequence and da > db else \
            "A found inside B" if al.subsequence else "whole songs aligned"
        a, b = self._pair()
        same = "the same song" if a == b else f"alignment cost {al.distance:.2f} (how closely the path fits; most pairs 0.65–0.95)"
        self.info.setText(f"{kind} · {same}")
        self._move_playhead(self.state.position)

    # --- playback ---------------------------------------------------------------------

    def _move_playhead(self, seconds: float) -> None:
        pair, al, cur = self._pair(), self.alignment, self.state.current_track
        on_a = pair is not None and cur == pair[0]
        on_b = pair is not None and cur == pair[1]
        self.line_a.setVisible(on_a)
        self.line_b.setVisible(on_b)
        if on_a:
            self.line_a.setValue(seconds)
        if on_b:
            self.line_b.setValue(seconds)
        # Where the alignment puts the other song (only when one of them plays).
        other = None
        if al is not None and on_a and not on_b:
            other = al.b_at(seconds)
            if other is not None:
                self.aligned_b.setValue(other)
        elif al is not None and on_b and not on_a:
            other = al.a_at(seconds)
            if other is not None:
                self.aligned_a.setValue(other)
        self.aligned_b.setVisible(on_a and not on_b and other is not None)
        self.aligned_a.setVisible(on_b and not on_a and other is not None)
        self.jump.setEnabled(al is not None and (on_a or on_b))

    def _to_decks(self) -> None:
        pair, al = self._pair(), self.alignment
        if pair is None or al is None or not len(al.path_a):
            return
        a, b = pair
        start = self.state.position if self.state.current_track == a else float(al.path_a[0])
        tb = al.b_at(start)
        if tb is None:
            start, tb = float(al.path_a[0]), float(al.path_b[0])
        # Monotonic path for interpolation (DTW paths repeat times where one song waits for the other).
        pa, idx = np.unique(al.path_a, return_index=True)
        self.state.send_to_decks([DeckSpec(a, start), DeckSpec(b, tb, align=(0, pa, al.path_b[idx]))],
                                 replace=True)

    def jump_aligned(self) -> None:
        pair, al = self._pair(), self.alignment
        cur, pos = self.state.current_track, self.state.position
        if pair is None or al is None:
            return
        a, b = pair
        if cur == a:
            t = al.b_at(pos)
            target = (b, t if t is not None else float(al.path_b[0 if pos < al.path_a[0] else -1]))
        elif cur == b:
            t = al.a_at(pos)
            target = (a, t if t is not None else float(al.path_a[0 if pos < al.path_b[0] else -1]))
        else:
            return
        self.state.request_seek(*target)

    def _click(self, event) -> None:
        pair = self._pair()
        if (pair is None or event.button() != Qt.MouseButton.LeftButton
                or not self.plot.sceneBoundingRect().contains(event.scenePos())):
            return
        p = self.plot.getPlotItem().vb.mapSceneToView(event.scenePos())
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.state.request_seek(pair[1], float(np.clip(p.y(), 0, max(self.durations[1] - 0.1, 0))))
        else:
            self.state.request_seek(pair[0], float(np.clip(p.x(), 0, max(self.durations[0] - 0.1, 0))))


# --- similar songs ----------------------------------------------------------------------------


class SongsTab(QWidget):
    compareRequested = Signal(int, int)

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1
        self.results: list[tuple[int, float]] = []
        self._hist: np.ndarray | None = None
        self._held: int | None = None    # a result being auditioned: keep the list as it is

        self.caption = QLabel("Play or select a song")
        self.caption.setWordWrap(True)
        self.k = QSpinBox(prefix="Show ", minimum=3, maximum=200, value=20)
        remember(self.k, "across/songs_shown")
        self.k.valueChanged.connect(lambda _v: self._update(force=True))
        top = QHBoxLayout()
        top.addWidget(self.caption, 1)
        top.addWidget(self.k)
        self.list = _tree(["Song", "Similarity"])
        self.list.itemDoubleClicked.connect(lambda *_: self._play())
        self.list.currentItemChanged.connect(lambda *_: self._update_buttons())

        self.play = QPushButton("Play")
        self.play.clicked.connect(self._play)
        self.select = QPushButton("Show both in 3D")
        self.select.setToolTip("Select the two songs, so both trajectories are drawn")
        self.select.clicked.connect(self._select_both)
        self.compare = QPushButton("Compare the two songs")
        self.compare.clicked.connect(self._compare)
        self.save = QPushButton("Save playlist…")
        self.save.setToolTip("This song and the similar ones, as an M3U playlist")
        self.save.clicked.connect(lambda: self.track >= 0 and _save_playlist(
            self, self.state, f"like {self.state.label(self.track)}.m3u8".replace("/", "-"),
            [(self.track, None)] + [(t, None) for t, _ in self.results]))
        self.decks = QPushButton("Send to decks")
        self.decks.setToolTip(f"This song and the first {MAX_DECKS - 1} similar ones on the Audition decks, "
                              "each cued at the moment that sounds most like the whole song")
        self.decks.clicked.connect(self._to_decks)
        bottom = wrap_row(self.play, self.select, self.compare, self.decks, self.save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(self.list, 1)
        layout.addWidget(bottom)
        layout.addWidget(_hint("Songs that spend their time in the same sound states (how much of each "
                               "song falls in each state, compared with the Jensen-Shannon distance). "
                               "Order and tempo do not matter. Double-click to play."))

        state.embeddingChanged.connect(self._on_embedding)
        state.focusChanged.connect(lambda _t: self._update())
        state.shownChanged.connect(lambda _ids: self._update())
        self._update_buttons()

    def _on_embedding(self, emb) -> None:
        self._hist = state_histograms(emb) if emb.states is not None else None
        self._update(force=True)

    def _update(self, force: bool = False) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        tid = self.state.focused_song()
        if not force and (tid == self.track or (tid == self._held and self.track >= 0)):
            return
        self._held = None
        self.track = tid
        self.list.clear()
        self.results = []
        if self._hist is None:
            self.caption.setText(f"Space '{emb.name}' has no sound states")
        elif tid < 0:
            self.caption.setText("Click a song in the song list")
        else:
            self.results = similar_songs(emb, tid, k=self.k.value(), histograms=self._hist)
            self.caption.setText(f"Songs that use the same sounds as <b>{self.state.label(tid)}</b> "
                                 f"(space '{emb.name}', {emb.n_states} states):")
            for t, d in self.results:
                item = QTreeWidgetItem([self.state.label(t), f"{1 - d:.0%}"])
                item.setToolTip(0, self.state.label(t))
                item.setToolTip(1, f"Jensen-Shannon distance {d:.3f}")
                self.list.addTopLevelItem(item)
        self._update_buttons()

    def _selected(self) -> int | None:
        item = self.list.currentItem()
        i = self.list.indexOfTopLevelItem(item) if item else -1
        return self.results[i][0] if 0 <= i < len(self.results) else None

    def _update_buttons(self) -> None:
        has = self._selected() is not None
        for b in (self.play, self.select, self.compare):
            b.setEnabled(has)
        self.save.setEnabled(bool(self.results))
        self.decks.setEnabled(bool(self.results))

    def _to_decks(self) -> None:
        emb = self.state.embedding
        if emb is None or self.track < 0:
            return
        ids = [self.track] + [t for t, _ in self.results[:MAX_DECKS - 1]]
        self.state.send_to_decks([DeckSpec(t, typical_moment(emb, t)) for t in ids if t in emb], replace=True)

    def _play(self) -> None:
        t = self._selected()
        if t is not None:
            self._held = t
            self.state.request_seek(t, 0.0)

    def _select_both(self) -> None:
        t = self._selected()
        if t is not None and self.track >= 0:
            self.state.set_shown([self.track, t])

    def _compare(self) -> None:
        t = self._selected()
        if t is not None and self.track >= 0:
            self.compareRequested.emit(self.track, t)
