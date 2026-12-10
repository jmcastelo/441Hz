"""The sound states of the current space, across the current selection.

Left: which states each song uses (rows = songs, columns = states, most used states first; the
strip on top shows each state's colour, as in the 3D view). Right: how states follow each other
(row = from, column = to; self-repeats left out), for the whole selection or just the playing song.
States are named by their number and what they sound like ("3 · loud, bright"), over the columns
and beside the transition rows. Clicks play "tours", one excerpt after another at its own length
(click again: the next one; Space: stop):
- a usage cell: every stretch of that state in that song;
- a state's name or colour: its longest stretch in each of the songs that use it most;
- a transition cell: the places where one state turns into the other.
Shift+click puts examples on the Audition decks instead.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QCursor, QFont, QFontMetrics, QGuiApplication, QPainter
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


class ColumnNames(QWidget):
    """Names written upwards over the columns 0, 1, … of a plot (one per unit of x), following its
    zoom and size; clicking a name reports its column."""

    clicked = Signal(int)
    hovered = Signal(int)            # column under the pointer, -1 when none

    def __init__(self, plot: pg.PlotWidget, height: int = 140, parent=None):
        super().__init__(parent)
        self.plot = plot
        self.names: list[str] = []
        self.full_height = height
        self.setFixedHeight(0)
        self.setMouseTracking(True)
        vb = plot.getPlotItem().vb
        vb.sigRangeChanged.connect(self._fit)
        vb.sigResized.connect(self._fit)

    def set_names(self, names: list[str]) -> None:
        self.names = names
        self._fit()

    def _font_px(self) -> int:
        return int(min(11, self._x(1) - self._x(0) - 2)) if self.names else 0

    def _fit(self, *_args) -> None:
        """Take room only when the columns are wide enough to write in."""
        want = self.full_height if self._font_px() >= 7 else 0
        if self.height() != want:
            self.setFixedHeight(want)
        self.update()

    def _x(self, v: float) -> float:
        """x of the plot's data coordinate v, in this widget's pixels."""
        scene = self.plot.getPlotItem().vb.mapViewToScene(QPointF(v, 0))
        pt = self.plot.viewport().mapToGlobal(self.plot.mapFromScene(scene))
        return float(self.mapFromGlobal(pt).x())

    def _column(self, x: float) -> int:
        for i in range(len(self.names)):
            if self._x(i) <= x < self._x(i + 1):
                return i
        return -1

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        px = self._font_px()
        if px < 7:                        # columns too narrow to write in (the header is then hidden)
            return
        p = QPainter(self)
        font = QFont(self.font())
        font.setPixelSize(px)
        p.setFont(font)
        fm = QFontMetrics(font)
        p.setPen(self.palette().color(self.foregroundRole()))
        room = self.height() - 4
        for i, name in enumerate(self.names):
            x = (self._x(i) + self._x(i + 1)) / 2 + (fm.ascent() - fm.descent()) / 2
            if not (0 <= x <= self.width() + px):
                continue
            p.save()
            p.translate(x, self.height() - 2)
            p.rotate(-90)
            p.drawText(0, 0, fm.elidedText(name, Qt.TextElideMode.ElideRight, room))
            p.restore()
        p.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        i = self._column(event.position().x())
        if i >= 0 and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(i)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self.hovered.emit(self._column(event.position().x()))

    def leaveEvent(self, _event) -> None:  # noqa: N802
        self.hovered.emit(-1)


class StatesPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.rows: list[int] = []            # track ids of the heatmap rows
        self._strip: dict[int, float] = {}   # id(plot) → depth of its colour strip (data units)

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
        self.usage.getAxis("bottom").setStyle(showValues=False)      # the names are over the columns
        self.trans.getAxis("bottom").setStyle(showValues=False)
        self.trans_strip_x, self.trans_strip_y = pg.ImageItem(), pg.ImageItem()
        self.trans.addItem(self.trans_strip_x)
        self.trans.addItem(self.trans_strip_y)

        # State names over the columns of both maps (and beside the transition rows, see _show).
        self.usage_names, self.trans_names = ColumnNames(self.usage), ColumnNames(self.trans)
        splitter = QSplitter()
        for plot, names in ((self.usage, self.usage_names), (self.trans, self.trans_names)):
            names.setToolTip("Click a state's name to hear it in the songs that use it most")
            names.clicked.connect(self._state_click)
            names.hovered.connect(self._name_hover)
            box = QWidget()
            col = QVBoxLayout(box)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(0)
            col.addWidget(names)
            col.addWidget(plot, 1)
            splitter.addWidget(box)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        self.hint_text = ("Hover for details · click to hear (one excerpt after another; click again: "
                          "next, Space: stop): a cell of the left map = that state in that song; a state's "
                          "name or colour = that state in several songs; a transition = where one state "
                          "turns into the other · Shift+click: examples on the Audition decks")
        hint = self.hint = QLabel(self.hint_text)
        hint.setStyleSheet("color: gray;")
        hint.setWordWrap(True)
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
        state.tourChanged.connect(self._on_tour)
        self.trans.getPlotItem().vb.sigResized.connect(self._label_trans_rows)
        self.trans.installEventFilter(self)

    # --- drawing ----------------------------------------------------------------------

    def _show(self) -> None:
        info = self.state.state_info()
        emb = self.state.embedding
        if info is None:
            self.title.setText(f"Space '{emb.name}' has no sound states" if emb is not None else "")
            for img in (self.usage_img, self.strip, self.trans_img, self.trans_strip_x, self.trans_strip_y):
                img.clear()
            self.usage_names.set_names([])
            self.trans_names.set_names([])
            self.trans.getAxis("left").setTicks([[]])
            self.trans.getAxis("left").setWidth(None)
            return
        used = int((info.shares > 0).sum())
        top = info.order[:5]
        self.title.setText(f"Space '{emb.name}': {info.n} states ({emb.settings.get('state_model', '?')}), "
                           f"{used} in use; the 5 most used cover {info.shares[top].sum():.0%} of the time")
        names = [info.name(int(s)) for s in info.order]
        self._trans_rows_mode = None
        self.usage_names.set_names(names)
        self.trans_names.set_names(names)
        self._label_trans_rows()
        self._show_usage()
        self._show_transitions()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if obj is self.trans and event.type() == event.Type.Resize:
            self._label_trans_rows()
        return False

    def _label_trans_rows(self, *_args) -> None:
        """The transition rows: state names if the rows are tall enough to read, else numbers, else none."""
        info, axis = self.state.state_info(), self.trans.getAxis("left")
        if info is None:
            return
        # The matrix keeps square cells, so its rows are as tall as the narrower side allows; judged with
        # room for the names and the colour bar beside it (fixed, so the choice cannot flip back and forth).
        side = min(self.trans.getPlotItem().vb.height(), self.trans.width() - 176 - 90)
        row_px = side / max(info.n, 1)
        mode = "names" if row_px >= 12 else "numbers" if row_px >= 8 else "none"
        if mode == getattr(self, "_trans_rows_mode", None):
            return
        self._trans_rows_mode = mode
        if mode == "none":
            axis.setTicks([[]])
            axis.setWidth(None)
        else:
            label_rows(axis, [info.name(int(s)) if mode == "names" else str(int(s)) for s in info.order],
                       self.font(), max_width=160)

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
        self._strip[id(self.usage)] = strip_h + 0.1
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
        self._strip[id(self.trans)] = w + 0.1
        self.trans.setRange(xRange=(-w - 0.1, k), yRange=(-w - 0.1, k), padding=0.01)

    # --- interaction ------------------------------------------------------------------

    def _cell(self, plot: pg.PlotWidget, scene_pos) -> tuple[int, int] | None:
        """(column, row) under the pointer, in display order; -1 for the colour strip of the states
        (above the columns, or left of the transition rows); None elsewhere."""
        info = self.state.state_info()
        if info is None or not plot.sceneBoundingRect().contains(scene_pos):
            return None
        p = plot.getPlotItem().vb.mapSceneToView(scene_pos)
        strip = self._strip.get(id(plot), 0.0)

        def index(v: float, n: int) -> int | None:
            if 0 <= v < n:
                return int(np.floor(v))
            return -1 if -strip <= v < 0 else None

        c = index(p.x(), info.n)
        r = index(p.y(), len(self.rows) if plot is self.usage else info.n)
        if c is None or r is None or (c == -1 and r == -1) or (plot is self.usage and c == -1):
            return None
        return c, r

    def _state_tip(self, s: int) -> str:
        return self.state.state_info().describe(s, self.state.label) + \
            "\n\nClick: hear it in the songs that use it most"

    def _name_hover(self, column: int) -> None:
        info = self.state.state_info()
        if column < 0 or info is None:
            QToolTip.hideText()
            return
        QToolTip.showText(QCursor.pos(), self._state_tip(int(info.order[column])), self)

    def _usage_hover(self, cell) -> None:
        if cell is None:
            QToolTip.hideText()
            return
        info, emb = self.state.state_info(), self.state.embedding
        s = int(info.order[cell[0]])
        if cell[1] == -1:
            QToolTip.showText(QCursor.pos(), self._state_tip(s), self.usage)
            return
        tid = self.rows[cell[1]]
        i = int(np.flatnonzero(emb.track_ids == tid)[0])
        QToolTip.showText(QCursor.pos(), f"{self.state.label(tid)}: {info.histograms[i, s]:.1%} of its time "
                          f"in state {info.name(s)}\nClick: hear each stretch of it in this song\n\n"
                          f"{info.describe(s, self.state.label)}", self.usage)

    def _state_click(self, column: int) -> None:
        """A state's name or colour: its longest stretch in several songs (Shift: on the decks)."""
        info = self.state.state_info()
        if info is None or not 0 <= column < info.n:
            return
        s = int(info.order[column])
        if _shift():
            self.state.send_to_decks([DeckSpec(t, at) for t, at in info.examples(s, prefer=self.state.focus)],
                                     replace=True)
            return
        self.state.request_excerpts(info.state_tour(s, prefer=self.state.focus), key=("state", s))

    def _usage_click(self, cell) -> None:
        if cell is None:
            return
        if cell[1] == -1:
            self._state_click(cell[0])
            return
        info = self.state.state_info()
        s, tid = int(info.order[cell[0]]), self.rows[cell[1]]
        if _shift():
            self.state.send_to_decks([DeckSpec(t, at) for t, at in info.examples(s, prefer=tid)], replace=True)
            return
        self.state.request_excerpts(info.song_tour(tid, s), key=("song", s, tid))

    def _trans_hover(self, cell) -> None:
        if cell is None:
            QToolTip.hideText()
            return
        info = self.state.state_info()
        if -1 in cell:
            QToolTip.showText(QCursor.pos(), self._state_tip(int(info.order[max(cell)])), self.trans)
            return
        a, b = int(info.order[cell[1]]), int(info.order[cell[0]])
        counts, probs = self._trans
        where = "the focused song" if self._song_scope() >= 0 else "the selection"
        QToolTip.showText(QCursor.pos(), f"{info.name(a)} → {info.name(b)}\n{probs[a, b]:.0%} of the changes "
                          f"out of state {a} ({int(counts[a, b])} times in {where})\n"
                          f"Click: hear where it happens", self.trans)

    def _song_scope(self) -> int:
        """The focused song when transitions are shown for it alone, else -1."""
        return self.state.focused_song() if self.scope.currentData() == "song" else -1

    def _trans_click(self, cell) -> None:
        if cell is None:
            return
        if -1 in cell:
            self._state_click(max(cell))
            return
        info = self.state.state_info()
        a, b = int(info.order[cell[1]]), int(info.order[cell[0]])
        if _shift():
            self.state.send_to_decks([DeckSpec(tid, self._before_change(tid, t, a)) for tid, t in
                                      info.examples(a, prefer=self.state.focus, then=b)], replace=True)
            return
        song = self._song_scope()
        self.state.request_excerpts(info.change_tour(a, b, song=song, prefer=self.state.focus),
                                    key=("change", a, b, song))

    def _on_tour(self, tour) -> None:
        """Say what the tour plays (if it is one of ours)."""
        info = self.state.state_info()
        if tour is None or info is None or not isinstance(tour[0], tuple) or \
                tour[0][0] not in ("song", "state", "change"):
            self.hint.setText(self.hint_text)
            return
        key, i, n, (tid, start, end) = tour
        what = {"song": lambda: f"state {info.name(key[1])}",
                "state": lambda: f"state {info.name(key[1])}",
                "change": lambda: f"{info.name(key[1])} → {info.name(key[2])}"}[key[0]]()
        self.hint.setText(f"Playing {i + 1} of {n}: {what} · {self.state.label(tid)}, {_fmt_time(start)}–"
                          f"{_fmt_time(end)} ({end - start:.0f} s) · click again: next · Space: stop")

    def _before_change(self, tid: int, t: float, a: int) -> float:
        """A little before a stretch of state `a` starting at t ends (the stretch may be long)."""
        emb = self.state.embedding
        states, times = emb.track_states(tid), emb.track_times(tid)
        i = int(np.searchsorted(times, t))
        while i + 1 < len(states) and states[i + 1] == a:
            i += 1
        change = float(times[min(i + 1, len(times) - 1)])
        return max(t, change - 4.0)
