"""The sound states of the current space, across the current selection.

Left: which states each song uses (rows = songs, columns = states, most used states first or by
sound, alike states side by side; the strip on top shows each state's colour, as in the 3D view). Right: how states follow each other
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
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QCursor, QFont, QFontMetrics, QGuiApplication
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSplitter, QToolTip, QVBoxLayout, QWidget

from ..analysis.states import transition_counts
from ..audition import DeckSpec
from .plot_names import label_rows
from .colorbar import attach, image_bar, set_levels
from .plot_style import bare, frame
from .persist import remember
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


class NamesAxis(pg.AxisItem):
    """The plot's top axis, with the names of columns 0, 1, … (one per unit of x) written upwards
    over them, inside the plot's frame; it follows zoom and size, and shrinks to a plain line when
    the columns are too narrow to write in."""

    FULL = 140      # px of height when the names show

    def __init__(self):
        super().__init__("top")
        self.names: list[str] = []
        bare(self)
        self.setHeight(0)

    def set_names(self, names: list[str]) -> None:
        self.names = names
        self._fit()

    def _x(self, v: float) -> float:
        """x of data coordinate v, in this axis's pixels."""
        vb = self.linkedView()
        return self.mapFromScene(vb.mapViewToScene(QPointF(v, 0))).x()

    def _font_px(self) -> int:
        if not self.names or self.linkedView() is None:
            return 0
        return int(min(11, self._x(1) - self._x(0) - 2))

    def _fit(self) -> None:
        want = self.FULL if self._font_px() >= 7 else 0
        if self.height() != want:
            self.setHeight(want)
        self.update()

    def linkedViewChanged(self, view, newRange=None):  # noqa: N802 - pyqtgraph API (also on resize)
        super().linkedViewChanged(view, newRange)
        self._fit()

    def column_at(self, scene_pos) -> int:
        """The column whose name is under a scene position (-1: none)."""
        if not self.names or self.height() == 0 or not self.sceneBoundingRect().contains(scene_pos):
            return -1
        v = self.linkedView().mapSceneToView(scene_pos).x()
        return int(np.floor(v)) if 0 <= v < len(self.names) else -1

    def paint(self, p, *args):
        super().paint(p, *args)
        px = self._font_px()
        if px < 7 or self.height() == 0:
            return
        font = QFont(self.font())
        font.setPixelSize(px)
        p.setFont(font)
        fm = QFontMetrics(font)
        p.setPen(pg.mkPen("#aaaab4"))
        rect = self.boundingRect()
        room = rect.height() - 6
        for i, name in enumerate(self.names):
            x = (self._x(i) + self._x(i + 1)) / 2 + (fm.ascent() - fm.descent()) / 2
            if not rect.left() - px <= x <= rect.right() + px:
                continue
            p.save()
            p.translate(x, rect.bottom() - 4)
            p.rotate(-90)
            p.drawText(0, 0, fm.elidedText(name, Qt.TextElideMode.ElideRight, int(room)))
            p.restore()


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
        remember(self.songs, "states/songs")
        self.songs.currentIndexChanged.connect(lambda _i: self._show_usage())
        self.scope = QComboBox()
        self.scope.addItem("Transitions: whole selection", "library")
        self.scope.addItem("Transitions: focused song", "song")
        remember(self.scope, "states/scope")
        self.scope.currentIndexChanged.connect(lambda _i: self._show_transitions())
        self.order_box = QComboBox()
        self.order_box.addItem("Order: most used first", "use")
        self.order_box.addItem("Order: by sound", "sound")
        self.order_box.setItemData(0, "The states from the most used in the selection to the least",
                                   Qt.ItemDataRole.ToolTipRole)
        self.order_box.setItemData(1, "Alike states side by side (a path through their colours by sound), so "
                                      "related states show as neighbouring columns and blocks",
                                   Qt.ItemDataRole.ToolTipRole)
        remember(self.order_box, "states/order")
        self.order_box.currentIndexChanged.connect(lambda _i: self._show())
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.order_box)
        top.addWidget(self.songs)
        top.addWidget(self.scope)

        self.usage = _plot()
        self.usage_img = pg.ImageItem()
        self.strip = pg.ImageItem()
        self.usage.addItem(self.usage_img)
        self.usage.addItem(self.strip)
        self.usage_bar = image_bar("viridis", "share of the song's time (%)")
        attach(self.usage_bar, self.usage_img, self.usage.getPlotItem())
        self.usage.setLabel("bottom", "state")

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

        # State names over the columns of both maps, in their top axes (and beside the transition
        # rows, see _label_trans_rows).
        self.usage_names, self.trans_names = NamesAxis(), NamesAxis()
        self.names_of = {}
        splitter = QSplitter()
        for plot, names in ((self.usage, self.usage_names), (self.trans, self.trans_names)):
            plot.getPlotItem().setAxisItems({"top": names})
            plot.getPlotItem().showAxis("top")
            self.names_of[id(plot)] = names
            splitter.addWidget(plot)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        remember(splitter, "states/splitter")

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
            plot.scene().sigMouseMoved.connect(lambda pos, plot=plot, f=hover: self._moved(plot, pos, f))
            plot.scene().sigMouseClicked.connect(lambda ev, plot=plot, f=click: self._clicked(plot, ev, f))
        state.embeddingChanged.connect(lambda _e: self._show())
        state.stateColorsChanged.connect(self._show)
        state.shownChanged.connect(lambda _ids: self._show_usage())
        state.focusChanged.connect(lambda _t: (self._show_usage(), self._show_transitions()))
        state.tourChanged.connect(self._on_tour)
        self.trans.getPlotItem().vb.sigResized.connect(self._label_trans_rows)
        self.trans.installEventFilter(self)

    def order(self, info) -> np.ndarray:
        """The states in display order: most used first, or by sound (`StateInfo.by_sound`)."""
        return info.by_sound if self.order_box.currentData() == "sound" else info.order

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
        top = info.order[:5]                    # (most used, whatever the display order)
        self.title.setText(f"Space '{emb.name}': {info.n} states ({emb.settings.get('state_model', '?')}), "
                           f"{used} in use; the 5 most used cover {info.shares[top].sum():.0%} of the time")
        names = [info.name(int(s)) for s in self.order(info)]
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
            label_rows(axis, [info.name(int(s)) if mode == "names" else str(int(s)) for s in self.order(info)],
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
            h = info.histograms[[index[t] for t in rows]][:, self.order(info)]       # (songs, states)
            hi = max(float(h.max()) * 100, 1e-6)
            self.usage_img.setImage(h.T.astype(np.float32) * 100, levels=(0, hi))
            set_levels(self.usage_bar, 0, hi)
            self.usage_img.setRect(0, 0, k, len(rows))
            label_rows(self.usage.getAxis("left"),
                       [self.state.label(t) for t in rows] if len(rows) <= LABEL_ROWS else [], self.font())
        colors = (self.state.state_palette(info.emb)[:k][self.order(info)] * 255).astype(np.uint8)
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
        img = probs[np.ix_(self.order(info), self.order(info))]
        hi = max(float(np.percentile(img, 99.5)) * 100, 1e-6)
        self.trans_img.setImage(img.T.astype(np.float32) * 100, levels=(0, hi))
        set_levels(self.trans_bar, 0, hi)
        self.trans_img.setRect(0, 0, k, k)
        colors = (self.state.state_palette(info.emb)[:k][self.order(info)] * 255).astype(np.uint8)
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

    def _moved(self, plot: pg.PlotWidget, pos, hover) -> None:
        column = self.names_of[id(plot)].column_at(pos)
        if column >= 0:
            self._name_hover(column)
        else:
            hover(self._cell(plot, pos))

    def _clicked(self, plot: pg.PlotWidget, ev, click) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        column = self.names_of[id(plot)].column_at(ev.scenePos())
        if column >= 0:
            self._state_click(column)
        else:
            click(self._cell(plot, ev.scenePos()))

    def _state_tip(self, s: int) -> str:
        return self.state.state_info().describe(s, self.state.label) + \
            "\n\nClick: hear it in the songs that use it most"

    def _name_hover(self, column: int) -> None:
        info = self.state.state_info()
        if column < 0 or info is None:
            QToolTip.hideText()
            return
        QToolTip.showText(QCursor.pos(), self._state_tip(int(self.order(info)[column])), self)

    def _usage_hover(self, cell) -> None:
        if cell is None:
            QToolTip.hideText()
            return
        info, emb = self.state.state_info(), self.state.embedding
        s = int(self.order(info)[cell[0]])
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
        s = int(self.order(info)[column])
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
        s, tid = int(self.order(info)[cell[0]]), self.rows[cell[1]]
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
            QToolTip.showText(QCursor.pos(), self._state_tip(int(self.order(info)[max(cell)])), self.trans)
            return
        a, b = int(self.order(info)[cell[1]]), int(self.order(info)[cell[0]])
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
        a, b = int(self.order(info)[cell[1]]), int(self.order(info)[cell[0]])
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
