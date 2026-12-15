"""Inside one song: self-similarity, sound-state timeline, novelty and sections.

Shows the focused song (clicked in the song list, or played; else the first checked one) in the
current space.
Every view follows the playhead; clicking any of them plays from that moment. (Spectrograms and
other measures over time are in the Timelines panel.)
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from ..analysis.similarity import novelty, pool, section_boundaries, self_similarity, time_grid
from .space_view import SILENT_RGBA, state_palette
from .colorbar import attach, image_bar, set_levels
from .plot_style import frame, limit
from .persist import remember
from .state import AppState

MAX_SEGMENTS = 2000   # longer recordings are pooled before the self-similarity matrix
GRID_BINS = 1200      # time resolution of the images
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
BOUNDARY = pg.mkPen("#f5a623", width=1, style=Qt.PenStyle.DashLine)
BG = "#121216"
TITLE = {"color": "#aaaab4", "size": "9pt"}
MARGINS = (2, 2, 14, 2)    # room around the time plots, so the last tick number is not cut


def _title(plot: pg.PlotItem, title: str, tip: str) -> None:
    """A short title over the plot; the tooltip explains how to read it."""
    plot.setTitle(title, **TITLE)
    # pyqtgraph sizes the title row to the whole text, which would push a narrow plot (and its colour
    # bar) out of its pane; let the title shrink instead (a narrow pane then clips it).
    label = plot.titleLabel
    update_min = label.updateMin            # recomputed on every resize and text change

    def height_only():
        update_min()
        label.setMinimumWidth(0)
        for hint in (Qt.SizeHint.MinimumSize, Qt.SizeHint.PreferredSize):
            label._sizeHint[hint] = (0, label._sizeHint[hint][1])
        label.updateGeometry()

    label.updateMin = height_only
    height_only()
    plot.setToolTip(tip)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _plot(widget: pg.GraphicsLayoutWidget, row: int, label: str) -> pg.PlotItem:
    p = widget.addPlot(row=row, col=0)
    p.setMenuEnabled(False)
    p.hideButtons()
    p.getAxis("left").setWidth(48)
    p.setLabel("left", label)
    p.setMouseEnabled(x=True, y=False)
    frame(p)
    return p


class SongPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1
        self.duration = 0.0

        # --- controls ---
        self.title = QLabel("No song")
        self.title.setStyleSheet("font-weight: bold;")
        self.kernel = QDoubleSpinBox(prefix="Section scale: ", suffix=" s", minimum=2, maximum=60, value=10,
                                     decimals=0, singleStep=2)
        self.kernel.setToolTip("Width of the novelty kernel: how long a passage must be to count as a section")
        remember(self.kernel, "song/section_scale")
        self.kernel.valueChanged.connect(lambda _v: self._analyse())
        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        top = QHBoxLayout()
        for w in (self.title, self.kernel):
            top.addWidget(w)
        top.addStretch(1)
        top.addWidget(self.info)

        # --- self-similarity ---
        self.ssm_plot = pg.PlotWidget(background=BG)
        self.ssm_plot.setAspectLocked(True)
        self.ssm_plot.setMenuEnabled(False)
        self.ssm_plot.hideButtons()
        self.ssm_plot.invertY(True)
        self.ssm_plot.setLabel("bottom", "time (s)")
        frame(self.ssm_plot)
        self.ssm_plot.getPlotItem().layout.setContentsMargins(2, 2, 2, 2)   # its colour bar has room
        _title(self.ssm_plot.getPlotItem(), "Self-similarity: bright = alike",
               "Each point compares two moments of the song (time across and down): bright where they "
               "sound alike.\nRepeated sections show as bright squares and diagonal stripes; the "
               "diagonal is each moment with itself.\nClick to play from that moment.")
        self.ssm_img = pg.ImageItem()
        self.ssm_plot.addItem(self.ssm_img)
        self.ssm_bar = image_bar("inferno", "similarity (cosine)")
        attach(self.ssm_bar, self.ssm_img, self.ssm_plot.getPlotItem())
        self.cross_v = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
        self.cross_h = pg.InfiniteLine(angle=0, pen=PLAYHEAD)
        for line in (self.cross_v, self.cross_h):
            self.ssm_plot.addItem(line)

        # --- time-aligned strips ---
        self.strips = pg.GraphicsLayoutWidget()
        self.strips.setBackground(BG)
        self.strips.ci.setContentsMargins(*MARGINS)
        self.state_plot = _plot(self.strips, 0, "state")
        self.state_img = pg.ImageItem()
        self.state_plot.addItem(self.state_img)
        self.state_plot.getAxis("left").setTicks([[]])
        _title(self.state_plot, "Sound states over time",
               "The sound state of every moment, in the state colours of the current space (grey: "
               "silence).\nDashed lines: section boundaries. Click to play from that moment.")
        self.nov_plot = _plot(self.strips, 1, "novelty")
        self.nov_plot.setLabel("bottom", "time (s)")
        self.nov_curve = self.nov_plot.plot(pen=pg.mkPen("#3dd6d0", width=1.5))
        _title(self.nov_plot, "Novelty: how much the sound changes",
               "High where the song turns into something different (measured on the self-similarity "
               "at the section scale).\nThe strongest peaks become section boundaries (dashed lines). "
               "Click to play from that moment.")
        self.strips.ci.layout.setRowStretchFactor(0, 1)
        self.strips.ci.layout.setRowStretchFactor(1, 3)
        self.playheads = []
        for p in (self.state_plot, self.nov_plot):
            if p is not self.state_plot:
                p.setXLink(self.state_plot)
            line = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
            p.addItem(line)
            self.playheads.append(line)
        self.boundary_lines: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []

        splitter = QSplitter()
        splitter.addWidget(self.ssm_plot)
        splitter.addWidget(self.strips)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        remember(splitter, "song/splitter")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)

        self.ssm_plot.scene().sigMouseClicked.connect(lambda ev: self._click(self.ssm_plot.plotItem, ev))
        self.strips.scene().sigMouseClicked.connect(self._click_strips)
        state.embeddingChanged.connect(lambda _e: self._choose_track(force=True))
        state.focusChanged.connect(lambda _t: self._choose_track())
        state.currentTrackChanged.connect(lambda _t: self._move_playhead(self.state.position))
        state.shownChanged.connect(lambda _ids: self._choose_track())
        state.positionChanged.connect(self._move_playhead)

    # --- which song -------------------------------------------------------------------

    def _choose_track(self, force: bool = False) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        tid = self.state.focused_song()
        if tid != self.track or force:
            self.track = tid
            self._analyse()

    # --- analysis and drawing ---------------------------------------------------------

    def _analyse(self) -> None:
        emb, tid = self.state.embedding, self.track
        for plot, line in self.boundary_lines:
            plot.removeItem(line)
        self.boundary_lines = []
        if emb is None or tid < 0:
            self.title.setText("No song: click one in the song list")
            for img in (self.ssm_img, self.state_img):
                img.clear()
            self.nov_curve.clear()
            return
        rows = emb.rows(tid)
        times = emb.times[rows]
        self.duration = float(times[-1] + emb.durations[rows][-1])
        self.title.setText(self.state.label(tid))

        # Self-similarity in the current space (silent segments set apart), on a uniform time grid.
        x, t = pool(emb.coords[rows].astype(np.float64), times, MAX_SEGMENTS)
        ssm = self_similarity(x)
        idx, width = time_grid(t, self.duration, GRID_BINS)
        img = ssm[np.ix_(idx, idx)].astype(np.float32)
        levels = tuple(np.percentile(img, [5, 99.5]))
        self.ssm_img.setImage(img, levels=levels)
        set_levels(self.ssm_bar, *levels)
        self.ssm_img.setRect(0, 0, self.duration, self.duration)
        limit(self.ssm_plot, (0, self.duration), (0, self.duration))
        self.ssm_plot.setRange(xRange=(0, self.duration), yRange=(0, self.duration), padding=0)

        # Novelty and sections.
        seg = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        k = max(4, int(round(self.kernel.value() / max(seg, 1e-3))) // 2 * 2)
        nov = novelty(ssm, kernel_size=k)
        self.nov_curve.setData(t, nov)
        bounds = section_boundaries(nov, t, min_gap=self.kernel.value())
        for b in bounds:
            for p in (self.state_plot, self.nov_plot):
                line = pg.InfiniteLine(pos=float(b), angle=90, pen=BOUNDARY)
                p.addItem(line)
                self.boundary_lines.append((p, line))

        # State timeline.
        if emb.states is not None:
            states = emb.states[rows]
            colors = state_palette(emb.n_states)[np.maximum(states, 0)]
            colors[states < 0] = SILENT_RGBA
            sidx, _ = time_grid(times, self.duration, GRID_BINS * 2)
            self.state_img.setImage((colors[sidx][:, None, :] * 255).astype(np.uint8))
            self.state_img.setRect(0, 0, self.duration, 1)
        else:
            self.state_img.clear()

        model = emb.settings.get("state_model", "?")
        self.info.setText(f"{len(bounds) + 1} sections · {len(times)} segments · space '{emb.name}' · "
                          f"states: {model}")
        for p in (self.state_plot, self.nov_plot):
            limit(p, (0, self.duration))
        self.state_plot.setXRange(0, self.duration, padding=0)
        self._move_playhead(self.state.position)

    def _move_playhead(self, seconds: float) -> None:
        here = self.track >= 0 and self.track == self.state.current_track
        for line in self.playheads + [self.cross_v, self.cross_h]:
            line.setVisible(here)
            line.setValue(seconds)

    # --- interaction ------------------------------------------------------------------

    def _seek(self, seconds: float) -> None:
        if self.track >= 0:
            self.state.request_seek(self.track, float(np.clip(seconds, 0, max(self.duration - 0.1, 0))))

    def _click(self, plot: pg.PlotItem, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not plot.sceneBoundingRect().contains(event.scenePos()):
            return
        self._seek(plot.vb.mapSceneToView(event.scenePos()).x())

    def _click_strips(self, event) -> None:
        for p in (self.state_plot, self.nov_plot):
            if p.sceneBoundingRect().contains(event.scenePos()):
                self._click(p, event)
                return
