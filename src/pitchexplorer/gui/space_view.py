"""3D view of the shared space (pygfx on wgpu/Vulkan): library cloud, song trajectories, playhead.

GPU picking: hover a trajectory or the cloud for (track, time); click (without dragging) to play
from there. 2D panels use pyqtgraph; this is the only pygfx widget.
"""

from __future__ import annotations

import time

import numpy as np
import pygfx as gfx
import pyqtgraph as pg
from PySide6.QtGui import QColor, QCursor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QSpinBox, QToolTip, QVBoxLayout,
                               QWidget)
from rendercanvas.qt import QRenderWidget

from ..analysis.similarity import smooth as smooth_traj
from .state import AppState

TAIL = 24          # segments in the playhead's fading tail
CLICK_SLOP = 4.0   # pixels the pointer may move between down and up and still count as a click
BACKGROUND = "#121216"
HOME = (6.8, 6.8, 3.8)  # initial camera position; PCs are scaled so PC1 has unit std


def _rgba(color: QColor, alpha: float = 1.0) -> tuple[float, float, float, float]:
    return color.redF(), color.greenF(), color.blueF(), alpha


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


class SpaceView(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.scale = 1.0
        self._traj_cache: dict[int, np.ndarray] = {}
        self._track_objs: dict[int, list[gfx.WorldObject]] = {}
        self._cloud_rows = np.zeros(0, dtype=np.int64)  # embedding row of every cloud point
        self._cmap = pg.colormap.get("viridis")
        self._down: tuple[float, float] | None = None
        self._frame_times: list[float] = []

        # --- controls ---
        self.dims = []
        controls = QHBoxLayout()
        self.projection = QComboBox()
        self.projection.addItem("PCA", "pca")
        self.projection.addItem("UMAP", "umap")
        self.projection.setToolTip("UMAP is available when the space was fitted with it. Its axes have "
                                   "no meaning and only nearby distances are reliable.")
        self.projection.currentIndexChanged.connect(self._on_projection)
        controls.addWidget(self.projection)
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
        self.cloud_size = QSpinBox(prefix="Cloud: ", suffix=" pts", minimum=1000, maximum=5_000_000,
                                   singleStep=10_000, value=30_000)
        self.cloud_size.setKeyboardTracking(False)
        self.cloud_size.valueChanged.connect(self._rebuild_cloud)
        for w in (self.smooth, self.color_mode, self.cloud_check, self.cloud_size):
            controls.addWidget(w)
        controls.addStretch(1)
        self.variance = QLabel()
        controls.addWidget(self.variance)

        # --- 3D scene ---
        self.canvas = QRenderWidget(self, update_mode="ondemand", vsync=True)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.scene = gfx.Scene()
        self.scene.add(gfx.Background.from_color(BACKGROUND))
        self.camera = gfx.PerspectiveCamera(45, 16 / 9)
        self.camera.world.reference_up = (0, 0, 1)  # Z (third chosen PC) points up
        self.camera.local.position = HOME           # before the controller: it needs a non-zero distance
        self.camera.look_at((0, 0, 0))
        self.controller = gfx.OrbitController(self.camera, register_events=self.renderer, target=(0, 0, 0))

        self.axes = gfx.Group()
        self.tracks = gfx.Group()
        self.scene.add(self.axes, self.tracks)

        # Cloud: additive blending is order independent, so a dense cloud glows instead of flickering.
        self.cloud = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMaterial(size=2.0, color=(0.55, 0.6, 0.7, 0.2), alpha_mode="add",
                               depth_write=False, pick_write=True))
        self.scene.add(self.cloud)

        # Playhead: preallocated buffers, updated in place ~30x per second.
        self.tail = gfx.Line(
            gfx.Geometry(positions=np.full((TAIL + 1, 3), np.nan, np.float32),
                         colors=np.zeros((TAIL + 1, 4), np.float32)),
            gfx.LineMaterial(thickness=6, color_mode="vertex", alpha_mode="blend", aa=True,
                             render_queue=3000))
        self.head = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMarkerMaterial(size=16, color="#ffffff", marker="circle", edge_width=2,
                                     edge_color="#000000", aa=True, render_queue=3100))
        self.tail.visible = self.head.visible = False
        self.scene.add(self.tail, self.head)

        self.canvas.request_draw(self._draw)
        self.renderer.add_event_handler(self._on_pointer, "pointer_down", "pointer_up", "pointer_move")

        self.fps = QLabel()
        self.fps.setStyleSheet("color: #888;")
        controls.addWidget(self.fps)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.canvas, 1)

        state.embeddingChanged.connect(self._on_embedding)
        state.selectionChanged.connect(lambda _ids: self._rebuild_tracks())
        state.currentTrackChanged.connect(lambda _tid: self._rebuild_tracks())
        state.positionChanged.connect(self._update_head)

    # --- rendering --------------------------------------------------------------------

    def _draw(self) -> None:
        t0 = time.perf_counter()
        self.renderer.render(self.scene, self.camera)
        self._frame_times.append(time.perf_counter() - t0)
        if len(self._frame_times) >= 30:
            ms = 1000 * float(np.median(self._frame_times))
            self.fps.setText(f"  render {ms:.1f} ms")
            self._frame_times.clear()

    def _redraw(self) -> None:
        self.canvas.request_draw()

    # --- picking ----------------------------------------------------------------------

    def _pick(self, event) -> tuple[int, float] | None:
        """(track_id, seconds) under the pointer, or None."""
        emb = self.state.embedding
        info = getattr(event, "pick_info", None) or {}
        obj, vi = info.get("world_object"), info.get("vertex_index")
        if emb is None or obj is None or vi is None:
            return None
        if obj is self.cloud:
            if vi >= len(self._cloud_rows):
                return None
            row = int(self._cloud_rows[vi])
            tid = int(emb.segment_owner(np.array([row]))[0])
            local = row - emb.rows(tid).start
        else:
            tid = getattr(obj, "track_id", None)
            if tid is None:
                return None
            local = int(vi)
        times = emb.track_times(tid)
        return tid, float(times[min(local, len(times) - 1)])

    def _on_pointer(self, event) -> None:
        if event.type == "pointer_down" and event.button == 1:
            self._down = (event.x, event.y)
        elif event.type == "pointer_up" and event.button == 1 and self._down is not None:
            dx, dy = event.x - self._down[0], event.y - self._down[1]
            self._down = None
            if dx * dx + dy * dy <= CLICK_SLOP ** 2:
                hit = self._pick(event)
                if hit is not None:
                    self.state.request_seek(*hit)
        elif event.type == "pointer_move" and not event.buttons:
            hit = self._pick(event)
            if hit is None:
                QToolTip.hideText()
            else:
                tid, t = hit
                QToolTip.showText(QCursor.pos(), f"{self.state.label(tid)}\n{_fmt_time(t)}  (click to play)",
                                  self.canvas)

    # --- helpers ----------------------------------------------------------------------

    def _dims(self) -> list[int]:
        return [0, 1, 2] if self._umap() else [s.value() - 1 for s in self.dims]

    def _shown_tracks(self) -> list[int]:
        emb = self.state.embedding
        if emb is None:
            return []
        ids = [t for t in self.state.selection if t in emb]
        cur = self.state.current_track
        if cur >= 0 and cur in emb and cur not in ids:
            ids.append(cur)
        return ids

    def _umap(self) -> bool:
        return self.projection.currentData() == "umap"

    def _coords(self) -> np.ndarray:
        """All segment coordinates in the current projection (PCA components or UMAP)."""
        emb = self.state.embedding
        return emb.umap if self._umap() else emb.coords

    def _trajectory(self, tid: int) -> np.ndarray:
        """Smoothed, scaled float32 coordinates (n, 3) of a track in the chosen dimensions."""
        if tid not in self._traj_cache:
            x = self._coords()[self.state.embedding.rows(tid)][:, self._dims()]
            self._traj_cache[tid] = (smooth_traj(x, self.smooth.value()) * self.scale).astype(np.float32)
        return self._traj_cache[tid]

    # --- scene building ---------------------------------------------------------------

    def _on_embedding(self, emb) -> None:
        has_umap = emb.umap is not None
        model = self.projection.model()
        model.item(1).setEnabled(has_umap)
        self.projection.blockSignals(True)
        if not has_umap:
            self.projection.setCurrentIndex(0)
        self.projection.blockSignals(False)
        self._setup_projection()

    def _on_projection(self, *_):
        self._setup_projection()

    def _setup_projection(self) -> None:
        emb = self.state.embedding
        if emb is None:
            return
        umap = self._umap()
        for spin in self.dims:
            spin.setEnabled(not umap)
        k = emb.coords.shape[1]
        reset = any(s.value() > k for s in self.dims)
        for i, spin in enumerate(self.dims):
            spin.blockSignals(True)
            if reset:
                spin.setValue(i + 1)
            spin.setMaximum(k)
            spin.blockSignals(False)
        # One global scale (not per axis) keeps true proportions; silence is left out of it.
        ref = self._coords()[~emb.silent, 0] if (~emb.silent).any() else self._coords()[:, 0]
        if umap:
            # UMAP puts small islands far away; a robust spread keeps the main mass readable.
            spread = 1.4826 * float(np.median(np.abs(ref - np.median(ref))))
        else:
            spread = float(ref.std())
        self.scale = 1.0 / max(spread, 1e-9)
        self._rebuild()
        self.home()

    def home(self) -> None:
        """Reset the camera to look at the origin from the default direction."""
        self.camera.local.position = HOME
        self.camera.look_at((0, 0, 0))
        self.controller.target = (0, 0, 0)
        self._redraw()

    def _rebuild(self, *_):
        if self.state.embedding is None:
            return
        self._traj_cache.clear()
        evr = self.state.embedding.explained_variance_ratio
        d = self._dims()
        if self._umap():
            self.variance.setText("UMAP of the top PCs (display only)")
        else:
            self.variance.setText("  ".join(f"PC{i + 1} {evr[i]:.0%}" for i in d) +
                                  f"  (Σ {sum(evr[i] for i in d):.0%})")
        self._rebuild_axes()
        self._rebuild_cloud()
        self._rebuild_tracks()

    def _rebuild_axes(self) -> None:
        self.axes.clear()
        length = 4.0
        names = ["UMAP 1", "UMAP 2", "UMAP 3"] if self._umap() else [f"PC{d + 1}" for d in self._dims()]
        for i, name in enumerate(names):
            end = np.zeros(3, np.float32)
            end[i] = length
            self.axes.add(gfx.Line(gfx.Geometry(positions=np.array([-end, end])),
                                   gfx.LineMaterial(thickness=1, color=(0.5, 0.5, 0.55, 0.6))))
            label = gfx.Text(text=name, font_size=14, screen_space=True, anchor="bottom-left",
                             material=gfx.TextMaterial(color="#aaaab4"))
            label.local.position = end * 1.05
            self.axes.add(label)
        self._redraw()

    def _rebuild_cloud(self, *_):
        emb = self.state.embedding
        if emb is None or not self.cloud_check.isChecked() or emb.silent.all():
            self.cloud.visible = False
            self._redraw()
            return
        audible = np.flatnonzero(~emb.silent)  # silence would only add far-away outliers
        n = min(self.cloud_size.value(), len(audible))
        rows = np.sort(np.random.default_rng(0).choice(audible, size=n, replace=False))
        self._cloud_rows = rows
        pos = (self._coords()[rows][:, self._dims()] * self.scale).astype(np.float32)
        self.cloud.geometry = gfx.Geometry(positions=pos)
        self.cloud.material.color = (0.55, 0.6, 0.7, float(np.clip(3000.0 / n, 0.04, 0.35)))
        self.cloud.visible = True
        self._redraw()

    def _rebuild_tracks(self) -> None:
        self.tracks.clear()
        self._track_objs.clear()
        if self.state.embedding is None:
            return
        by_time = self.color_mode.currentIndex() == 1
        for tid in self._shown_tracks():
            x = self._trajectory(tid)
            if len(x) < 2:
                continue
            base = self.state.color(tid)
            if by_time:
                colors = self._cmap.map(np.linspace(0, 1, len(x)), mode="float").astype(np.float32)
                colors[:, 3] = 0.9
            else:
                colors = np.tile(np.float32(_rgba(base, 0.9)), (len(x), 1))
            current = tid == self.state.current_track
            line = gfx.Line(gfx.Geometry(positions=x, colors=colors),
                            gfx.LineMaterial(thickness=3.5 if current else 2.5, color_mode="vertex",
                                             aa=True, pick_write=True))
            ends = gfx.Points(gfx.Geometry(positions=x[[0, -1]],
                                           colors=np.array([_rgba(base), (1, 1, 1, 0.9)], np.float32)),
                              gfx.PointsMarkerMaterial(size=11, color_mode="vertex", marker="circle",
                                                       edge_width=1, edge_color="#000", aa=True))
            line.track_id = tid
            self.tracks.add(line, ends)
            self._track_objs[tid] = [line, ends]
        self._update_head(self.state.position)

    def _update_head(self, seconds: float) -> None:
        emb, tid = self.state.embedding, self.state.current_track
        if emb is None or tid < 0 or tid not in emb:
            self.head.visible = self.tail.visible = False
            self._redraw()
            return
        x = self._trajectory(tid)
        i = emb.segment_at(tid, seconds) - emb.rows(tid).start
        seg = x[max(0, i - TAIL):i + 1]

        hp = self.head.geometry.positions
        hp.data[0] = x[i]
        hp.update_full()
        self.head.visible = True

        tp, tc = self.tail.geometry.positions, self.tail.geometry.colors
        tp.data[:] = np.nan                     # NaN vertices are not drawn
        tp.data[:len(seg)] = seg
        if len(seg) >= 2:
            rgb = np.array(_rgba(self.state.color(tid))[:3], np.float32) * 0.4 + 0.6
            tc.data[:len(seg), :3] = rgb
            tc.data[:len(seg), 3] = np.linspace(0.05, 1.0, len(seg))
        tp.update_full()
        tc.update_full()
        self.tail.visible = len(seg) >= 2
        self._redraw()
