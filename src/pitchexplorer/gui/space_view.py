"""3D view of the shared space: library cloud, song trajectories and the playhead."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6.QtGui import QColor, QVector3D
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget)

from ..analysis.similarity import smooth as smooth_traj
from .state import AppState

TAIL = 24  # segments in the playhead's fading tail


def _rgba(color: QColor, alpha: float = 1.0) -> tuple[float, float, float, float]:
    return color.redF(), color.greenF(), color.blueF(), alpha


class SpaceView(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.scale = 1.0
        self._traj_cache: dict[int, np.ndarray] = {}
        self._track_items: dict[int, list[gl.GLGraphicsItem.GLGraphicsItem]] = {}
        self._cmap = pg.colormap.get("viridis")

        # --- controls ---
        self.dims = []
        controls = QHBoxLayout()
        for axis, default in zip("XYZ", range(3)):
            spin = QSpinBox(prefix=f"{axis}: PC", minimum=1, maximum=99, value=default + 1)
            spin.valueChanged.connect(self._rebuild)
            controls.addWidget(spin)
            self.dims.append(spin)
        self.smooth = QSpinBox(prefix="Smoothing: ", minimum=1, maximum=64, value=8)
        self.smooth.setToolTip("Moving average over this many segments")
        self.smooth.valueChanged.connect(self._rebuild)
        self.color_mode = QComboBox()
        self.color_mode.addItems(["Colour by track", "Colour by time"])
        self.color_mode.currentIndexChanged.connect(self._rebuild)
        self.cloud_check = QCheckBox("Library cloud", checked=True)
        self.cloud_check.toggled.connect(self._rebuild_cloud)
        self.cloud_size = QSpinBox(prefix="Cloud: ", suffix=" pts", minimum=1000, maximum=1_000_000,
                                   singleStep=10_000, value=30_000)
        self.cloud_size.setKeyboardTracking(False)
        self.cloud_size.valueChanged.connect(self._rebuild_cloud)
        for w in (self.smooth, self.color_mode, self.cloud_check, self.cloud_size):
            controls.addWidget(w)
        controls.addStretch(1)
        self.variance = QLabel()
        controls.addWidget(self.variance)

        # --- 3D scene ---
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(QColor(18, 18, 22))
        self.view.opts["fov"] = 45
        self.cloud = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=2.0, pxMode=True)
        self.cloud.setGLOptions("additive")
        self.view.addItem(self.cloud)
        self.axes: list[gl.GLGraphicsItem.GLGraphicsItem] = []
        self.tail = gl.GLLinePlotItem(width=5, antialias=True, mode="line_strip")
        self.tail.setGLOptions("translucent")
        self.head = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=16, color=(1, 1, 1, 1), pxMode=True)
        self.head.setGLOptions("translucent")
        self.tail.setVisible(False)
        self.head.setVisible(False)
        self.view.addItem(self.tail)
        self.view.addItem(self.head)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.view, 1)

        state.embeddingChanged.connect(self._on_embedding)
        state.selectionChanged.connect(lambda _ids: self._rebuild_tracks())
        state.currentTrackChanged.connect(lambda _tid: self._rebuild_tracks())
        state.positionChanged.connect(self._update_head)

    # --- helpers ----------------------------------------------------------------------

    def _dims(self) -> list[int]:
        return [s.value() - 1 for s in self.dims]

    def _shown_tracks(self) -> list[int]:
        emb = self.state.embedding
        if emb is None:
            return []
        ids = [t for t in self.state.selection if t in emb]
        cur = self.state.current_track
        if cur >= 0 and cur in emb and cur not in ids:
            ids.append(cur)
        return ids

    def _trajectory(self, tid: int) -> np.ndarray:
        """Smoothed, scaled coordinates (n, 3) of a track in the chosen dimensions."""
        if tid not in self._traj_cache:
            x = self.state.embedding.track(tid)[:, self._dims()]
            self._traj_cache[tid] = smooth_traj(x, self.smooth.value()) * self.scale
        return self._traj_cache[tid]

    # --- scene building ---------------------------------------------------------------

    def _on_embedding(self, emb) -> None:
        k = emb.coords.shape[1]
        reset = any(s.value() > k for s in self.dims)  # current choice impossible in this embedding
        for i, spin in enumerate(self.dims):
            spin.blockSignals(True)
            if reset:
                spin.setValue(i + 1)
            spin.setMaximum(k)
            spin.blockSignals(False)
        # One global scale (not per axis) keeps the true proportions between PCs.
        self.scale = 1.0 / max(float(emb.coords[:, 0].std()), 1e-9)
        self._rebuild()
        self.view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=12, elevation=20, azimuth=45)

    def _rebuild(self, *_):
        if self.state.embedding is None:
            return
        self._traj_cache.clear()
        evr = self.state.embedding.explained_variance_ratio
        d = self._dims()
        self.variance.setText("  ".join(f"PC{i + 1} {evr[i]:.0%}" for i in d) +
                              f"  (Σ {sum(evr[i] for i in d):.0%})")
        self._rebuild_axes()
        self._rebuild_cloud()
        self._rebuild_tracks()

    def _rebuild_axes(self) -> None:
        for item in self.axes:
            self.view.removeItem(item)
        self.axes = []
        length = 4.0
        for i, name in enumerate(f"PC{d + 1}" for d in self._dims()):
            end = np.zeros(3)
            end[i] = length
            line = gl.GLLinePlotItem(pos=np.array([-end, end]), color=(0.5, 0.5, 0.55, 0.6), width=1)
            text = gl.GLTextItem(pos=end * 1.05, text=name, color=QColor(170, 170, 180))
            for item in (line, text):
                self.view.addItem(item)
                self.axes.append(item)

    def _rebuild_cloud(self, *_):
        emb = self.state.embedding
        if emb is None or not self.cloud_check.isChecked():
            self.cloud.setVisible(False)
            return
        n = min(self.cloud_size.value(), emb.n_segments)
        idx = np.random.default_rng(0).choice(emb.n_segments, size=n, replace=False)
        pos = emb.coords[idx][:, self._dims()] * self.scale
        alpha = float(np.clip(3000.0 / n, 0.04, 0.35))
        self.cloud.setData(pos=pos, color=(0.55, 0.6, 0.7, alpha), size=2.0)
        self.cloud.setVisible(True)

    def _rebuild_tracks(self) -> None:
        for items in self._track_items.values():
            for item in items:
                self.view.removeItem(item)
        self._track_items.clear()
        if self.state.embedding is None:
            return
        by_time = self.color_mode.currentIndex() == 1
        for tid in self._shown_tracks():
            x = self._trajectory(tid)
            if len(x) < 2:
                continue
            base = self.state.color(tid)
            if by_time:
                colors = self._cmap.map(np.linspace(0, 1, len(x)), mode="float")
                colors[:, 3] = 0.9
            else:
                colors = np.tile(_rgba(base, 0.85), (len(x), 1))
            current = tid == self.state.current_track
            line = gl.GLLinePlotItem(pos=x, color=colors, width=3 if current else 2,
                                     antialias=True, mode="line_strip")
            line.setGLOptions("translucent")
            ends = gl.GLScatterPlotItem(pos=x[[0, -1]], size=10, pxMode=True,
                                        color=np.array([_rgba(base), (1, 1, 1, 0.9)]))
            for item in (line, ends):
                self.view.addItem(item)
            self._track_items[tid] = [line, ends]
        self._update_head(self.state.position)

    def _update_head(self, seconds: float) -> None:
        emb, tid = self.state.embedding, self.state.current_track
        if emb is None or tid < 0 or tid not in emb:
            self.head.setVisible(False)
            self.tail.setVisible(False)
            return
        x = self._trajectory(tid)
        i = emb.segment_at(tid, seconds) - emb.rows(tid).start
        seg = x[max(0, i - TAIL):i + 1]
        color = self.state.color(tid)
        self.head.setData(pos=x[i:i + 1], color=(1, 1, 1, 1), size=16)
        self.head.setVisible(True)
        if len(seg) >= 2:
            alpha = np.linspace(0.05, 1.0, len(seg))
            rgba = np.column_stack([np.tile(_rgba(color)[:3], (len(seg), 1)), alpha])
            rgba[:, :3] = rgba[:, :3] * 0.4 + 0.6  # lighter than the trajectory itself
            self.tail.setData(pos=seg, color=rgba, width=6)
            self.tail.setVisible(True)
        else:
            self.tail.setVisible(False)
