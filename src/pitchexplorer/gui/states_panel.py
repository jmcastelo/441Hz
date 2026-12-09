"""The sound states of the current space, across the current selection.

Left: which states each song uses (rows = songs, columns = states, most used states first; the
strip on top shows each state's colour, as in the 3D view). Right: how states follow each other
(row = from, column = to; self-repeats left out), for the whole selection or just the playing song.
Hover for details; click to hear it: a long stretch of that state in that song, or a place where
one state turns into the other.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSplitter, QToolTip, QVBoxLayout, QWidget

from ..analysis.states import transition_counts
from ..audition import DeckSpec
from .plot_names import label_rows
from .space_view import state_palette
from .colorbar import attach, image_bar, set_levels
from .plot_style import frame
from .state import AppState

BG = "#121216"
MAX_ROWS = 400          # songs in the usage heatmap
LABEL_ROWS = 60         # above this many songs, rows are not labelled


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _plot() -> pg.PlotWidget:
    w = pg.PlotWidget(background=BG)
    w.setMenuEnabled(False)
    w.hideButtons()
    w.setMouseEnabled(False, False)
    w.invertY(True)
    frame(w)
    return w



def _shift() -> bool:
    return bool(QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)


class StatesPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.rows: list[int] = []            # track ids of the heatmap rows

        self.title = QLabel()
        self.title.setStyleSheet("color: gray;")
        self.songs = QComboBox()
        self.songs.addItem("Songs: checked and focused", "selected")
        self.songs.addItem("Songs: all", "all")
        self.songs.currentIndexChanged.connect(lambda _i: self._show_usage())
        self.scope = QComboBox()
        self.scope.addItem("Transitions: whole selection", "library")
        self.scope.addItem("Transitions: focused song", "song")
        self.scope.currentIndexChanged.connect(lambda _i: self._show_transitions())
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.songs)
        top.addWidget(self.scope)

        self.usage = _plot()
        self.usage_img = pg.ImageItem()
        self.strip = pg.ImageItem()
        self.usage.addItem(self.usage_img)
        self.usage.addItem(self.strip)
        self.usage_bar = image_bar("viridis", "share of the song's time (%)")
        attach(self.usage_bar, self.usage_img, self.usage.getPlotItem())
        self.usage.setLabel("bottom", "state (most used first)")

        self.trans = _plot()
        self.trans.setAspectLocked(True)
        self.trans_img = pg.ImageItem()
        self.trans.addItem(self.trans_img)
        self.trans_bar = image_bar("inferno", "chance of moving to that state (%)")
        attach(self.trans_bar, self.trans_img, self.trans.getPlotItem())
        self.trans.setLabel("bottom", "to state")
        self.trans.setLabel("left", "from state")
        self.trans_strip_x, self.trans_strip_y = pg.ImageItem(), pg.ImageItem()
        self.trans.addItem(self.trans_strip_x)
        self.trans.addItem(self.trans_strip_y)

        splitter = QSplitter()
        splitter.addWidget(self.usage)
        splitter.addWidget(self.trans)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        hint = QLabel("Hover for details · click a cell to hear it (usage: that state in that song; "
                      "transitions: a moment where one state turns into the other) · Shift+click: "
                      "examples from several songs on the Audition decks")
        hint.setStyleSheet("color: gray;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addWidget(hint)

        for plot, hover, click in ((self.usage, self._usage_hover, self._usage_click),
                                   (self.trans, self._trans_hover, self._trans_click)):
            plot.scene().sigMouseMoved.connect(lambda pos, plot=plot, f=hover: f(self._cell(plot, pos)))
            plot.scene().sigMouseClicked.connect(
                lambda ev, plot=plot, f=click: ev.button() == Qt.MouseButton.LeftButton
                and f(self._cell(plot, ev.scenePos())))
        state.embeddingChanged.connect(lambda _e: self._show())
        state.shownChanged.connect(lambda _ids: self._show_usage())
        state.focusChanged.connect(lambda _t: (self._show_usage(), self._show_transitions()))

    # --- drawing ----------------------------------------------------------------------

    def _show(self) -> None:
        info = self.state.state_info()
        emb = self.state.embedding
        if info is None:
            self.title.setText(f"Space '{emb.name}' has no sound states" if emb is not None else "")
            for img in (self.usage_img, self.strip, self.trans_img, self.trans_strip_x, self.trans_strip_y):
                img.clear()
            return
        used = int((info.shares > 0).sum())
        top = info.order[:5]
        self.title.setText(f"Space '{emb.name}': {info.n} states ({emb.settings.get('state_model', '?')}), "
                           f"{used} in use; the 5 most used cover {info.shares[top].sum():.0%} of the time")
        self._show_usage()
        self._show_transitions()

    def _show_usage(self) -> None:
        info, emb = self.state.state_info(), self.state.embedding
        if info is None:
            return
        if self.songs.currentData() == "all":
            rows = [int(t) for t in emb.track_ids]
        else:
            rows = [t for t in self.state.shown if t in emb]
            cur = self.state.focus
            if cur >= 0 and cur in emb and cur not in rows:
                rows.insert(0, cur)
        rows = sorted(rows, key=lambda t: self.state.label(t).lower())[:MAX_ROWS]
        self.rows = rows
        k = info.n
        if not rows:
            self.usage_img.clear()
            self.usage.getAxis("left").setTicks([[]])
        else:
            index = {int(t): i for i, t in enumerate(emb.track_ids)}
            h = info.histograms[[index[t] for t in rows]][:, info.order]       # (songs, states)
            hi = max(float(h.max()) * 100, 1e-6)
            self.usage_img.setImage(h.T.astype(np.float32) * 100, levels=(0, hi))
            set_levels(self.usage_bar, 0, hi)
            self.usage_img.setRect(0, 0, k, len(rows))
            label_rows(self.usage.getAxis("left"),
                       [self.state.label(t) for t in rows] if len(rows) <= LABEL_ROWS else [], self.font())
        colors = (state_palette(k)[info.order] * 255).astype(np.uint8)
        strip_h = max(0.6, 0.04 * max(len(rows), 1))
        self.strip.setImage(colors[:, None, :])
        self.strip.setRect(0, -strip_h - 0.1, k, strip_h)
        self.usage.setRange(xRange=(0, k), yRange=(-strip_h - 0.1, max(len(rows), 1)), padding=0.01)

    def _show_transitions(self) -> None:
        info, emb = self.state.state_info(), self.state.embedding
        if info is None:
            return
        k = info.n
        cur = self.state.focused_song()
        if self.scope.currentData() == "song" and cur >= 0:
            counts = transition_counts(emb, cur)
        else:
            counts = info.counts
        moves = counts.copy()
        np.fill_diagonal(moves, 0)
        probs = moves / np.maximum(moves.sum(axis=1, keepdims=True), 1e-9)
        self._trans = (counts, probs)
        img = probs[np.ix_(info.order, info.order)]
        hi = max(float(np.percentile(img, 99.5)) * 100, 1e-6)
        self.trans_img.setImage(img.T.astype(np.float32) * 100, levels=(0, hi))
        set_levels(self.trans_bar, 0, hi)
        self.trans_img.setRect(0, 0, k, k)
        colors = (state_palette(k)[info.order] * 255).astype(np.uint8)
        w = max(0.6, k * 0.03)
        self.trans_strip_x.setImage(colors[:, None, :])
        self.trans_strip_x.setRect(0, -w - 0.1, k, w)
        self.trans_strip_y.setImage(colors[None, :, :])
        self.trans_strip_y.setRect(-w - 0.1, 0, w, k)
        self.trans.setRange(xRange=(-w - 0.1, k), yRange=(-w - 0.1, k), padding=0.01)

    # --- interaction ------------------------------------------------------------------

    def _cell(self, plot: pg.PlotWidget, scene_pos) -> tuple[int, int] | None:
        """(column, row) under the pointer, in display order (None outside the image)."""
        info = self.state.state_info()
        if info is None or not plot.sceneBoundingRect().contains(scene_pos):
            return None
        p = plot.getPlotItem().vb.mapSceneToView(scene_pos)
        c, r = int(np.floor(p.x())), int(np.floor(p.y()))
        n_rows = len(self.rows) if plot is self.usage else info.n
        return (c, r) if 0 <= c < info.n and 0 <= r < n_rows else None

    def _usage_hover(self, cell) -> None:
        if cell is None:
            QToolTip.hideText()
            return
        info, emb = self.state.state_info(), self.state.embedding
        s, tid = int(info.order[cell[0]]), self.rows[cell[1]]
        i = int(np.flatnonzero(emb.track_ids == tid)[0])
        QToolTip.showText(QCursor.pos(), f"{self.state.label(tid)}: {info.histograms[i, s]:.1%} of its time "
                          f"in state {s}\n\n{info.describe(s, self.state.label)}", self.usage)

    def _usage_click(self, cell) -> None:
        if cell is None:
            return
        info = self.state.state_info()
        s, tid = int(info.order[cell[0]]), self.rows[cell[1]]
        if _shift():
            self.state.send_to_decks([DeckSpec(t, at) for t, at in info.examples(s, prefer=tid)], replace=True)
            return
        where = info.where_to_hear(s, prefer=tid)
        if where is not None:
            self.state.request_seek(*where)

    def _trans_hover(self, cell) -> None:
        if cell is None:
            QToolTip.hideText()
            return
        info = self.state.state_info()
        a, b = int(info.order[cell[1]]), int(info.order[cell[0]])
        counts, probs = self._trans
        where = "the focused song" if self.scope.currentData() == "song" else "the selection"
        QToolTip.showText(QCursor.pos(), f"State {a} → state {b}: {probs[a, b]:.0%} of the changes out of "
                          f"state {a} ({int(counts[a, b])} times in {where})\n"
                          f"{a}: {info.words(a)}\n{b}: {info.words(b)}", self.trans)

    def _trans_click(self, cell) -> None:
        if cell is None:
            return
        info = self.state.state_info()
        a, b = int(info.order[cell[1]]), int(info.order[cell[0]])
        if _shift():
            self.state.send_to_decks([DeckSpec(tid, self._before_change(tid, t, a)) for tid, t in
                                      info.examples(a, prefer=self.state.focus, then=b)], replace=True)
            return
        where = info.where_to_hear(a, prefer=self.state.focus, then=b)
        if where is not None:
            tid, t = where
            self.state.request_seek(tid, self._before_change(tid, t, a))

    def _before_change(self, tid: int, t: float, a: int) -> float:
        """A little before a stretch of state `a` starting at t ends (the stretch may be long)."""
        emb = self.state.embedding
        states, times = emb.track_states(tid), emb.track_times(tid)
        i = int(np.searchsorted(times, t))
        while i + 1 < len(states) and states[i + 1] == a:
            i += 1
        change = float(times[min(i + 1, len(times) - 1)])
        return max(t, change - 4.0)
