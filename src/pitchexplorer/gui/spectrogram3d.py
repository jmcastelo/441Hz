"""A song's spectrogram, or another vector measure, as a 3D surface (time × band × level), in pygfx.

A panel fed by the Timelines panel (its song and resolution); the chooser above the surface picks
what it shows. It follows the playhead with a bright line across the bands.
"""

from __future__ import annotations

import numpy as np
import pygfx as gfx
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget
from rendercanvas.qt import QRenderWidget

from .colorbar import ColorBar

MAX_COLUMNS = 800   # time resolution of the mesh
LENGTH, WIDTH, HEIGHT = 8.0, 3.0, 1.2   # world size of the surface: time, bands, level
SURFACES = [("Spectrogram", "spectrogram"), ("Harmony", "measure:harmony"), ("Timbre", "measure:timbre"),
            ("Spectral shape", "measure:spectrum")]


class SpectrogramSurface(QWidget):
    whatChanged = Signal(str)   # a timeline track key: what the surface should show now

    def __init__(self, parent=None):
        super().__init__(parent)
        self.duration = 1.0
        self.what = QComboBox()
        for label, key in SURFACES:
            self.what.addItem(label, key)
        self.what.setToolTip("Level per frequency band, per pitch class, per timbre coefficient, or spectral "
                             "shape (level relative to the beat's average)")
        self.what.setCurrentIndex(max(self.what.findData(QSettings().value("surface/what", "spectrogram")), 0))
        self.what.currentIndexChanged.connect(self._what_changed)
        self.caption = QLabel("Play a song, or pick one in the song list")
        self.caption.setStyleSheet("color: gray;")
        self.caption.setWordWrap(True)          # the panel is often narrow
        self.canvas = QRenderWidget(self, update_mode="ondemand", vsync=True)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.scene = gfx.Scene()
        self.scene.add(gfx.Background.from_color("#121216"))
        self.camera = gfx.PerspectiveCamera(40, 16 / 9)
        self.camera.world.reference_up = (0, 0, 1)
        self.camera.local.position = (LENGTH * 0.5, -WIDTH * 2.2, WIDTH * 2.0)
        self.camera.look_at((LENGTH / 2, WIDTH / 2, 0))
        self.controller = gfx.OrbitController(self.camera, register_events=self.renderer,
                                              target=(LENGTH / 2, WIDTH / 2, 0))
        self.mesh: gfx.Mesh | None = None
        self.playhead = gfx.Line(gfx.Geometry(positions=np.zeros((2, 3), np.float32)),
                                 gfx.LineMaterial(thickness=3, color="#ffffff", render_queue=3000))
        self.playhead.visible = False
        self.scene.add(self.playhead)
        self.labels = {}
        for key, text, pos in (("time", "time →", (LENGTH / 2, -0.35, 0)),
                               ("bands", "frequency →", (-0.2, WIDTH / 2, 0)),
                               ("level", "level", (-0.3, -0.3, HEIGHT))):
            label = gfx.Text(text=text, font_size=13, screen_space=True,
                             material=gfx.TextMaterial(color="#aaaab4"))
            label.local.position = pos
            self.scene.add(label)
            self.labels[key] = label
        self.canvas.request_draw(lambda: self.renderer.render(self.scene, self.camera))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        top.addWidget(QLabel("Show:"))
        top.addWidget(self.what)
        top.addStretch(1)
        layout.addLayout(top)
        layout.addWidget(self.caption)
        layout.addWidget(self.canvas, 1)
        self.bar = ColorBar()
        self.bar.setVisible(False)
        layout.addWidget(self.bar)

    def set_data(self, image: np.ndarray, duration: float, title: str, bands: str = "frequency →",
                 colormap: str = "magma", measure: str = "") -> None:
        """image: (time, bands), uniform in time (dB for a spectrogram). `measure`: what the colours
        (and heights) stand for, for the colour bar."""
        self.labels["bands"].set_text(bands)
        self.duration = max(duration, 1e-3)
        t = image.shape[0]
        if t > MAX_COLUMNS:  # average columns down to the mesh resolution
            f = int(np.ceil(t / MAX_COLUMNS))
            m = t // f * f
            image = image[:m].reshape(-1, f, image.shape[1]).mean(axis=1)
        nt, nb = image.shape
        lo, hi = np.percentile(image, [20, 99.7])  # contrast where the music is, not in the floor
        level = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)

        xs = np.linspace(0, LENGTH, nt, dtype=np.float32)
        ys = np.linspace(0, WIDTH, nb, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        positions = np.stack([gx, gy, level * HEIGHT], axis=-1).reshape(-1, 3)
        colors = pg.colormap.get(colormap).map(level.reshape(-1), mode="float").astype(np.float32)
        i = np.arange(nt - 1)[:, None] * nb + np.arange(nb - 1)[None, :]   # lower-left corner of each cell
        quads = np.stack([i, i + nb, i + 1, i + 1, i + nb, i + nb + 1], axis=-1).reshape(-1, 3)
        geometry = gfx.Geometry(positions=positions, indices=quads.astype(np.uint32), colors=colors)
        if self.mesh is not None:
            self.scene.remove(self.mesh)
        self.mesh = gfx.Mesh(geometry, gfx.MeshBasicMaterial(color_mode="vertex", side="both"))
        self.scene.add(self.mesh)
        self.caption.setText(f"{title} · drag to orbit, scroll to zoom")
        self.bar.set_scale(colormap, lo, hi, f"Colour and height: {measure}" if measure else "Colour and height")
        self.bar.setVisible(True)
        self.canvas.request_draw()

    def what_key(self) -> str:
        return self.what.currentData()

    def _what_changed(self, _i: int) -> None:
        QSettings().setValue("surface/what", self.what_key())
        self.whatChanged.emit(self.what_key())

    def clear(self, caption: str) -> None:
        """Show no surface, and say why."""
        if self.mesh is not None:
            self.scene.remove(self.mesh)
            self.mesh = None
        self.bar.setVisible(False)
        self.playhead.visible = False
        self.caption.setText(caption)
        self.canvas.request_draw()

    def set_playhead(self, seconds: float) -> None:
        x = LENGTH * float(np.clip(seconds / self.duration, 0, 1))
        pos = self.playhead.geometry.positions
        pos.data[:] = [(x, 0, HEIGHT * 1.05), (x, WIDTH, HEIGHT * 1.05)]
        pos.update_full()
        self.playhead.visible = True
        self.canvas.request_draw()
