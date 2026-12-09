"""Inside one song: self-similarity, spectrogram, sound-state timeline, novelty and sections.

Shows the playing track (or, when nothing plays, the first selected one) in the current space.
Every view follows the playhead; clicking any of them plays from that moment.
"""

from __future__ import annotations

import threading

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSplitter,
                               QVBoxLayout, QWidget)

from ..analysis.similarity import novelty, pool, section_boundaries, self_similarity, time_grid
from .space_view import SILENT_RGBA, state_palette
from .state import AppState

MAX_SEGMENTS = 2000   # longer recordings are pooled before the self-similarity matrix
GRID_BINS = 1200      # time resolution of the images
PLAYHEAD = pg.mkPen("#ffffff", width=1.5)
BOUNDARY = pg.mkPen("#f5a623", width=1, style=Qt.PenStyle.DashLine)
BG = "#121216"


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


class _Loader(QObject):
    """Decodes audio for the detailed spectrogram off the GUI thread."""
    done = Signal(int, object, float)   # track id, (bands, frames) dB image, duration

    def load(self, track_id: int, path: str, cfg) -> None:
        def work():
            try:
                import librosa

                from ..audio import load_audio

                y = load_audio(path, cfg.sample_rate)
                mel = librosa.feature.melspectrogram(y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft,
                                                     hop_length=cfg.hop_length, n_mels=128,
                                                     fmin=cfg.fmin, fmax=cfg.fmax)
                db = librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)
                frames = db.shape[1]
                factor = int(np.ceil(frames / 4000))  # at most 4000 columns
                if factor > 1:
                    m = frames // factor * factor
                    db = db[:, :m].reshape(db.shape[0], -1, factor).mean(axis=2)
                self.done.emit(track_id, db, len(y) / cfg.sample_rate)
            except Exception as exc:  # noqa: BLE001 - shown to the user as a status text
                self.done.emit(track_id, exc, 0.0)

        threading.Thread(target=work, daemon=True).start()


def _plot(widget: pg.GraphicsLayoutWidget, row: int, label: str) -> pg.PlotItem:
    p = widget.addPlot(row=row, col=0)
    p.setMenuEnabled(False)
    p.hideButtons()
    p.getAxis("left").setWidth(48)
    p.setLabel("left", label)
    p.setMouseEnabled(x=True, y=False)
    return p


class SongPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.track = -1
        self.duration = 0.0
        self._spec: tuple[np.ndarray, float] | None = None   # current spectrogram image, duration
        self._surface = None
        self._show_surface = lambda: None
        self._loader = _Loader(self)
        self._loader.done.connect(self._detailed_ready)

        # --- controls ---
        self.title = QLabel("No song")
        self.title.setStyleSheet("font-weight: bold;")
        self.kernel = QDoubleSpinBox(prefix="Section scale: ", suffix=" s", minimum=2, maximum=60, value=10,
                                     decimals=0, singleStep=2)
        self.kernel.setToolTip("Width of the novelty kernel: how long a passage must be to count as a section")
        self.kernel.valueChanged.connect(lambda _v: self._analyse())
        self.detailed = QCheckBox("Detailed spectrogram")
        self.detailed.setToolTip("Decode the audio for a frame-level spectrogram (else per-beat, instant)")
        self.detailed.toggled.connect(lambda _on: self._show_spectrogram())
        surface = QPushButton("3D surface")
        surface.setToolTip("Show the spectrogram as a 3D surface (time × frequency × level)")
        surface.clicked.connect(self._open_surface)
        self.info = QLabel()
        self.info.setStyleSheet("color: gray;")
        top = QHBoxLayout()
        for w in (self.title, self.kernel, self.detailed, surface):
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
        self.ssm_img = pg.ImageItem()
        self.ssm_img.setColorMap(pg.colormap.get("inferno"))
        self.ssm_plot.addItem(self.ssm_img)
        self.cross_v = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
        self.cross_h = pg.InfiniteLine(angle=0, pen=PLAYHEAD)
        for line in (self.cross_v, self.cross_h):
            self.ssm_plot.addItem(line)

        # --- time-aligned strips ---
        self.strips = pg.GraphicsLayoutWidget()
        self.strips.setBackground(BG)
        self.spec_plot = _plot(self.strips, 0, "band")
        self.spec_img = pg.ImageItem()
        self.spec_img.setColorMap(pg.colormap.get("magma"))
        self.spec_plot.addItem(self.spec_img)
        self.state_plot = _plot(self.strips, 1, "state")
        self.state_img = pg.ImageItem()
        self.state_plot.addItem(self.state_img)
        self.state_plot.getAxis("left").setTicks([[]])
        self.nov_plot = _plot(self.strips, 2, "novelty")
        self.nov_plot.setLabel("bottom", "time (s)")
        self.nov_curve = self.nov_plot.plot(pen=pg.mkPen("#3dd6d0", width=1.5))
        self.strips.ci.layout.setRowStretchFactor(0, 4)
        self.strips.ci.layout.setRowStretchFactor(1, 1)
        self.strips.ci.layout.setRowStretchFactor(2, 2)
        self.playheads = []
        for p in (self.spec_plot, self.state_plot, self.nov_plot):
            if p is not self.spec_plot:
                p.setXLink(self.spec_plot)
            line = pg.InfiniteLine(angle=90, pen=PLAYHEAD)
            p.addItem(line)
            self.playheads.append(line)
        self.boundary_lines: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []

        splitter = QSplitter()
        splitter.addWidget(self.ssm_plot)
        splitter.addWidget(self.strips)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)

        self.ssm_plot.scene().sigMouseClicked.connect(lambda ev: self._click(self.ssm_plot.plotItem, ev))
        self.strips.scene().sigMouseClicked.connect(self._click_strips)
        state.embeddingChanged.connect(lambda _e: self._choose_track(force=True))
        state.currentTrackChanged.connect(lambda _t: self._choose_track())
        state.selectionChanged.connect(lambda _ids: self._choose_track())
        state.positionChanged.connect(self._move_playhead)

    # --- which song -------------------------------------------------------------------

    def _choose_track(self, force: bool = False) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        tid = self.state.current_track
        if tid < 0 or tid not in emb:
            tid = next((t for t in self.state.selection if t in emb), -1)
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
            self.title.setText("No song: select or play one")
            for img in (self.ssm_img, self.spec_img, self.state_img):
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
        self.ssm_img.setImage(img, levels=tuple(np.percentile(img, [5, 99.5])))
        self.ssm_img.setRect(0, 0, self.duration, self.duration)
        self.ssm_plot.setRange(xRange=(0, self.duration), yRange=(0, self.duration), padding=0)

        # Novelty and sections.
        seg = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        k = max(4, int(round(self.kernel.value() / max(seg, 1e-3))) // 2 * 2)
        nov = novelty(ssm, kernel_size=k)
        self.nov_curve.setData(t, nov)
        bounds = section_boundaries(nov, t, min_gap=self.kernel.value())
        for b in bounds:
            for p in (self.spec_plot, self.state_plot, self.nov_plot):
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
        self.spec_plot.setXRange(0, self.duration, padding=0)
        self._show_spectrogram()
        self._move_playhead(self.state.position)

    def _show_spectrogram(self) -> None:
        tid = self.track
        if tid < 0:
            return
        if self.detailed.isChecked():
            self.spec_img.clear()
            self.info.setText(self.info.text().split(" · decoding")[0] + " · decoding audio…")
            track = self.state.project.tracks().get(tid)
            if track:
                self._loader.load(tid, track.path, self.state.project.cfg)
            return
        mel = self.state.project.store.load(tid, ("mel",))["mel"]  # (segments, bands) dB per beat
        times = self.state.embedding.track_times(tid)
        idx, _ = time_grid(times, self.duration, GRID_BINS)
        self._set_spectrogram(mel[idx], self.duration)

    def _detailed_ready(self, tid: int, result, duration: float) -> None:
        self.info.setText(self.info.text().split(" · decoding")[0])
        if tid != self.track or not self.detailed.isChecked():
            return
        if isinstance(result, Exception):
            self.info.setText(f"Could not decode: {result}")
            return
        self._set_spectrogram(result.T, duration)

    def _set_spectrogram(self, image: np.ndarray, duration: float) -> None:
        """image: (time, bands) in dB."""
        self._spec = (image, duration)
        hi = float(np.percentile(image, 99.5))
        self.spec_img.setImage(image, levels=(hi - 70, hi))
        self.spec_img.setRect(0, 0, duration, image.shape[1])
        self.spec_plot.setYRange(0, image.shape[1], padding=0)
        if self._surface is not None and self._surface.isVisible():
            self._surface.set_data(image, duration, self.title.text())

    def _move_playhead(self, seconds: float) -> None:
        here = self.track >= 0 and self.track == self.state.current_track
        for line in self.playheads + [self.cross_v, self.cross_h]:
            line.setVisible(here)
            line.setValue(seconds)
        if here and self._surface is not None and self._surface.isVisible():
            self._surface.set_playhead(seconds)

    # --- interaction ------------------------------------------------------------------

    def _seek(self, seconds: float) -> None:
        if self.track >= 0:
            self.state.request_seek(self.track, float(np.clip(seconds, 0, max(self.duration - 0.1, 0))))

    def _click(self, plot: pg.PlotItem, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not plot.sceneBoundingRect().contains(event.scenePos()):
            return
        self._seek(plot.vb.mapSceneToView(event.scenePos()).x())

    def _click_strips(self, event) -> None:
        for p in (self.spec_plot, self.state_plot, self.nov_plot):
            if p.sceneBoundingRect().contains(event.scenePos()):
                self._click(p, event)
                return

    def attach_surface(self, surface, show) -> None:
        """The 3D spectrogram panel, and a function that shows it (the app owns the panel)."""
        self._surface, self._show_surface = surface, show

    def feed_surface(self) -> None:
        """Give the 3D spectrogram panel the current song (when it becomes visible)."""
        if self._surface is not None and self._spec is not None:
            self._surface.set_data(*self._spec, self.title.text())
            self._surface.set_playhead(self.state.position)

    def _open_surface(self) -> None:
        if self._surface is not None:
            self._show_surface()
            self.feed_surface()
