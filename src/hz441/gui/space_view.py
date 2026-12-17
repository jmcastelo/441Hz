"""3D view (pygfx on wgpu/Vulkan): library cloud, song trajectories, playhead.

Axes: X, Y and Z each come from any source (a scalar measure, a component of any aligned space,
an axis of a 3D layout: UMAP, densMAP, PaCMAP or t-SNE, or of the Tonnetz: the circle of
fifths), see `embedding.axes`. The *base* space (toolbar) provides the segment layout, states,
silence and the similarity used for highlighting.

GPU picking: hover a trajectory or the cloud for (track, time, state, colour value); click
(without dragging) to hear that beat, double-click to play on from it. 2D panels use pyqtgraph; this is the only pygfx widget.
"""

from __future__ import annotations

import time

import numpy as np
import pygfx as gfx
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Signal
from PySide6.QtGui import QAction, QColor, QCursor
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMenu, QSpinBox, QToolButton,
                               QToolTip, QVBoxLayout, QWidget)
from sklearn.neighbors import NearestNeighbors

from ..analysis.meters import format_value
from ..embedding.axes import (TONNETZ_AXES, AxisSource, axis_ticks, describe, display_coords, display_scales,
                              saved_key_candidates, values)
from ..embedding.measures import MEASURES, SCALARS
from ..embedding.layout_quality import describe as quality_text
from ..embedding.layouts import label as layout_label
from ..embedding.layouts import ordered as ordered_layouts
from .colorbar import ColorBar
from .flow_layout import FlowLayout, pair
from .labels3d import Label, LabelCanvas, image_with_labels, project
from .persist import remember
from .picker import PickerCombo, add_song_groups
from .scene3d import Turning, perspective_camera
from .state import AppState

CLICK_SLOP = 4.0   # pixels the pointer may move between down and up and still count as a click
BACKGROUND = "#121216"
HOME = (6.8, 6.8, 3.8)  # initial camera position; axes are scaled to a spread of about 1
SIMILAR = 150      # cloud points highlighted as "sounds like now"
WALK_PIECES = 400  # the walk's last pieces drawn (an endless walk would grow without end)
FOLLOW = 0.15      # camera easing per frame when following the playhead
SILENT_RGBA = (0.35, 0.35, 0.38, 0.5)
HEAD_SIZE = 10     # the playing moment's white dot, px (a beat's dot is about 4)

# Trajectory lines: (thickness px, opacity) of the leading line (the playing song, or the only one
# shown) and of the others, all faint, thin and see-through; a hovered line is drawn whole and solid,
# as HOVER. Lines blend and leave the depth buffer alone, so the cloud, state map and markers stay
# visible through them. Each beat is a dot on its line, a little wider and more opaque than the line
# (`DOT_WIDER` px, opacity `DOT_ALPHA` + `DOT_GAIN` × the line's), so the beats stand out.
LINE_STYLES = [("on", "Lines: on"), ("window", "Lines: around playhead"), ("off", "Lines: off")]
LINE_OTHERS = [("whole", "Others: whole, faint"), ("seconds", "Others: same time (s)"),
               ("percent", "Others: same point (%)"), ("off", "Others: off")]
HIDDEN = -np.inf   # a stretch centre that draws nothing (Others: off)
LINE_LOOK = ((1.8, 0.5), (1.2, 0.12))      # the leading line, the others
WINDOW_LOOK = ((2.2, 0.9), (1.6, 0.5))     # the same, drawn as a stretch around the playhead: short, so stronger
WINDOW_WHOLE = (1.4, 0.3)                  # around the playhead, the other songs drawn whole (Others: whole)
HOVER = (2.6, 1.0)
WALK_LOOK = LINE_LOOK[0]                    # the walk's pieces: as the leading line
DOT_WIDER = 2.5
DOT_ALPHA, DOT_GAIN = 0.2, 1.5
WINDOW_FADE = 0.8  # opacity in a window falls as (1 - distance / half-width) ** WINDOW_FADE


class _Trajectory:
    """A drawn trajectory: its line and the dots at its beats, full positions, colours, times and current
    look."""

    def __init__(self, line, dots, x: np.ndarray, rgba: np.ndarray, times: np.ndarray, duration: float):
        self.line, self.dots, self.x, self.rgba, self.times, self.duration = line, dots, x, rgba, times, duration
        self.key: tuple | None = None   # what it was last styled with


COLOR_MODES = [("track", "Track"), ("time", "Time in song"), ("state", "Sound state"),
               ("confidence", "State confidence (GMM)"), ("speed", "Speed (section changes)")] + \
              [(f"m:{s}", MEASURES[s].label) for s in SCALARS]


def _rgba(color: QColor, alpha: float = 1.0) -> tuple[float, float, float, float]:
    return color.redF(), color.greenF(), color.blueF(), alpha


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def state_palette(n: int) -> np.ndarray:
    """n distinguishable colours (golden-angle hues, alternating lightness), (n, 4) float32."""
    out = np.empty((max(n, 1), 4), np.float32)
    for i in range(len(out)):
        c = QColor.fromHslF((i * 0.618034) % 1.0, 0.75, 0.62 if i % 2 == 0 else 0.48)
        out[i] = (c.redF(), c.greenF(), c.blueF(), 1.0)
    return out


def _caption(src: AxisSource, mixed_spaces: bool) -> str:
    """3D axis label: 'PC2', or 'harmony PC1' when axes come from several spaces."""
    if src.kind in ("measure", "time", "tonnetz") or not mixed_spaces:
        return src.short()
    return f"{src.space} {src.short()}"


class SpaceView(QWidget):
    """One 3D view. Several can be open; each has its own base space, axes, colours and camera,
    and they share the selection, the playhead and the passage markers (through AppState)."""

    activated = Signal()   # the user interacted with this view (it becomes the "active" one)

    def __init__(self, state: AppState, key: str = "view1", parent=None):
        super().__init__(parent)
        self.state = state
        self.key = key                                 # settings group of this view
        self.space_choice: str | None = None           # base space; None = follow the toolbar
        self._emb_cache: tuple | None = None
        self._xyz: np.ndarray | None = None          # (N, 3) display coordinates of every segment
        self._sources: list[AxisSource] = []
        self._cols: list[np.ndarray] = []                # each axis's values per segment, in its units
        self._scales: list[tuple[float, float]] = []     # each axis's (centre, spread) on screen
        self._traj_cache: dict[int, np.ndarray] = {}
        self._track_objs: dict[int, _Trajectory] = {}
        self._hover_tid: int | None = None             # trajectory under the pointer
        self._last_click: tuple | None = None          # (time, track, seconds) of the last beat clicked
        self._cloud_rows = np.zeros(0, dtype=np.int64)  # embedding row of every cloud point
        self._nn: NearestNeighbors | None = None        # over the cloud rows, in the base space
        self._similar_row = -1
        self._owner = np.zeros(0, dtype=np.int64)     # track id of every row
        self._cloud_groups: dict[str, list[int]] = {}
        self._speed: np.ndarray | None = None
        self._ranges: dict[str, tuple[float, float]] = {}
        self._viridis = pg.colormap.get("viridis")
        self._plasma = pg.colormap.get("plasma")
        self._down: tuple[float, float] | None = None
        self._frame_times: list[float] = []

        # --- controls: base space and axes ---
        self.axis_boxes: list[PickerCombo] = []
        row1 = FlowLayout()   # wraps onto more lines when the view is narrow
        self.space_box = QComboBox()
        self.space_box.setToolTip("Base space of this view: its cloud, states, colours, similar sounds and "
                                  "state map. 'Toolbar' follows the space chosen in the toolbar.")
        self.space_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.space_box.currentIndexChanged.connect(self._on_space_chosen)
        row1.addWidget(pair("Space:", self.space_box))
        for name in "XYZ":
            box = PickerCombo()
            box.setToolTip(f"{name} axis: a measure, time, or a component of a space (type to search)")
            box.currentIndexChanged.connect(self._on_axes_changed)
            row1.addWidget(pair(f"{name}:", box))
            self.axis_boxes.append(box)
        self.presets = QToolButton(text="Presets ")
        self.presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.presets.setMenu(QMenu(self.presets))
        self.presets.menu().aboutToShow.connect(self._fill_presets)
        row1.addWidget(self.presets)
        self.state_map = QCheckBox("State map")
        self.state_map.setToolTip("Draw the sound states as nodes (size = how much of the selection they cover, "
                                  "at the average position of their segments) linked to the states they "
                                  "most often move on to. Hover a node for a description; click to hear it.")
        remember(self.state_map, f"views/{self.key}/state_map")
        self.state_map.toggled.connect(lambda _on: self._update_state_map())
        self.links = QSpinBox(prefix="Links: ", minimum=0, maximum=10, value=2)
        self.links.setToolTip("Draw each state's most frequent transitions to other states "
                              "(bright end = where it goes)")
        remember(self.links, f"views/{self.key}/links")
        self.links.valueChanged.connect(lambda _v: self._update_state_map())
        row1.addWidget(self.state_map)
        row1.addWidget(self.links)

        # --- controls: appearance (same flow, after the axes) ---
        row2 = row1
        self.color_mode = QComboBox()
        for key, label in COLOR_MODES:
            self.color_mode.addItem(label, key)
        remember(self.color_mode, f"views/{self.key}/colour")
        self.color_mode.currentIndexChanged.connect(self._on_colors_changed)
        row2.addWidget(pair("Colour:", self.color_mode))
        settings = self._settings()
        self.lines = QComboBox()
        for key, label in LINE_STYLES:
            self.lines.addItem(label, key)
        self.lines.setToolTip("How song trajectories are drawn, thin and see-through (the playing song's a "
                              "little stronger), a dot at each beat. On: whole paths. Around playhead: only a "
                              "stretch of the playing song around the playhead (with no song in the player, "
                              "each path's stretch at the playhead's time). Off: no lines. Hover a line to highlight what is drawn of it, solid.")
        self.lines.setCurrentIndex(max(self.lines.findData(settings.value("lines", "window")), 0))
        self.lines.currentIndexChanged.connect(self._on_lines_changed)
        self.others = QComboBox()
        for key, label in LINE_OTHERS:
            self.others.addItem(label, key)
        self.others.setToolTip("Around playhead: how the other shown songs are drawn. Whole, faint: their whole "
                               "trajectory, faint. Same time: a stretch at the playhead's time in seconds. "
                               "Same point: a stretch at the same fraction of each song (half way = half way). Off: "
                               "only the playing song.")
        self.others.setCurrentIndex(max(self.others.findData(settings.value("lines_others", "whole")), 0))
        self.others.currentIndexChanged.connect(self._on_lines_changed)
        self.window = QSpinBox(prefix="± ", suffix=" s", minimum=1, maximum=120,
                               value=int(settings.value("lines_window", 5)))
        self.window.setToolTip("Around playhead: how far before and after the playhead the line is drawn, "
                               "fading towards both ends")
        self.window.valueChanged.connect(self._on_lines_changed)
        for w in (self.lines, self.others, self.window):
            row2.addWidget(w)
        self._show_line_options()
        self.cloud_check = QCheckBox("Cloud", checked=True)
        remember(self.cloud_check, f"views/{self.key}/cloud")
        self.cloud_check.toggled.connect(self._rebuild_cloud)
        self.cloud_size = QSpinBox(suffix=" pts", minimum=1000, maximum=5_000_000, singleStep=10_000, value=30_000)
        self.cloud_size.setKeyboardTracking(False)
        remember(self.cloud_size, f"views/{self.key}/cloud_size")
        self.cloud_size.valueChanged.connect(self._rebuild_cloud)
        self.cloud_from = PickerCombo()
        self.cloud_from.setToolTip("Which songs make up the cloud (and the similar-sound highlights): all, "
                                   "the checked ones, an artist or an album (type to search)")
        self.cloud_from.currentIndexChanged.connect(self._on_cloud_from)
        self.hide_silence = QCheckBox("Hide silence", checked=True)
        self.hide_silence.setToolTip("Leave silent segments out of the trajectories")
        remember(self.hide_silence, f"views/{self.key}/hide_silence")
        self.hide_silence.toggled.connect(self._rebuild)
        self.similar_check = QCheckBox("Similar sounds", checked=True)
        self.similar_check.setToolTip(f"While playing, light up the {SIMILAR} cloud points that sound most "
                                      "like the current moment (nearest in the full space, wherever they "
                                      "appear in this projection)")
        remember(self.similar_check, f"views/{self.key}/similar")
        self.similar_check.toggled.connect(lambda _on: self._update_similar(force=True))
        self.passages_check = QCheckBox("Similar passages",
                                        checked=settings.value("passages", True) in (True, "true"))
        self.passages_check.setToolTip("Mark the passage searched for in Across songs → Similar passages (a "
                                       "white diamond) and its matches (diamonds in their songs' colours)")
        self.passages_check.toggled.connect(self._on_passages_check)
        self.follow = QCheckBox("Follow playhead")
        self.follow.setToolTip("Keep the camera centred on the playhead while playing")
        remember(self.follow, f"views/{self.key}/follow")
        self.walk_check = QCheckBox("Walk", checked=settings.value("walk", True) in (True, "true"))
        self.walk_check.setToolTip("Draw the walk (Walks panel) as it plays: each piece in its song's colour, "
                                   "a dot where it starts, thin links for its jumps; and the waypoints "
                                   "(diamonds). Ctrl+click a beat (or near one) to start a walk there; "
                                   "Ctrl+Shift+click to add a waypoint for journeys")
        self.walk_check.toggled.connect(self._on_walk_check)
        for w in (self.cloud_check, self.cloud_size, self.cloud_from, self.hide_silence, self.similar_check,
                  self.passages_check, self.follow, self.walk_check):
            row2.addWidget(w)
        # Legend and render time: a status line under the canvas.
        self.legend = QLabel()
        self.legend.setStyleSheet("color: #888;")
        self.legend.setMinimumWidth(10)
        self.fps = QLabel()
        self.fps.setStyleSheet("color: #888;")
        self.quality = QLabel()             # how faithful the layout shown is (PC1–3 or a 3D layout of a space)
        self.quality.setStyleSheet("color: #888;")
        self.quality.setToolTip(
            "How faithfully this layout shows the space, against all its components (measured when it was "
            "fitted, on 20 000 audible beats):\n"
            "• neighbours kept: of each beat's 10 nearest beats in the space, the share also among its 10 "
            "nearest here (clumps you can trust);\n"
            "• distances ρ: how well distances here follow distances in the space (1 = same order); "
            "far: the same over far pairs only (is the large-scale arrangement right?).")
        self.colorbar = ColorBar()          # for colours that stand for values
        self.colorbar.setVisible(False)
        status = QHBoxLayout()
        status.addWidget(self.colorbar, 1)
        status.addWidget(self.legend, 1)
        status.addWidget(self.quality)
        status.addWidget(self.fps)

        # --- 3D scene ---
        self.canvas = LabelCanvas(self, update_mode="ondemand", vsync=True)
        self.renderer = gfx.WgpuRenderer(self.canvas)
        self.scene = gfx.Scene()
        self.scene.add(gfx.Background.from_color(BACKGROUND))
        self.camera = perspective_camera(45)                # Z up
        self.camera.local.position = HOME           # before the controller: it needs a non-zero distance
        self.camera.look_at((0, 0, 0))
        self.canvas.camera = self.camera            # the axis captions are painted by the canvas
        self.controller = Turning(self.camera, self.renderer, (0, 0, 0))

        self.axes = gfx.Group()
        self.tracks = gfx.Group()
        self.scene.add(self.axes, self.tracks)

        # Cloud: additive blending is order independent, so a dense cloud glows instead of flickering.
        self.cloud = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMaterial(size=2.0, color=(0.55, 0.6, 0.7, 0.2), alpha_mode="add",
                               depth_write=False, pick_write=True))
        self.similar = gfx.Points(
            gfx.Geometry(positions=np.full((SIMILAR, 3), np.nan, np.float32)),
            gfx.PointsMaterial(size=5.0, color=(1.0, 0.95, 0.6, 0.9), alpha_mode="add", depth_write=False,
                               render_queue=2900))
        self.similar.visible = False
        self.scene.add(self.cloud, self.similar)

        # Playhead: a preallocated point, moved in place ~30x per second.
        self.head = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMarkerMaterial(size=HEAD_SIZE, color="#ffffff", marker="circle", edge_width=1.5,
                                     edge_color="#000000", aa=True, render_queue=3100))
        self.head.visible = False
        self.scene.add(self.head)

        # Similar passages (from the "Across songs" panel): a ring for the source, diamonds for matches.
        self.markers = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32), colors=np.zeros((1, 4), np.float32),
                         sizes=np.ones(1, np.float32)),
            gfx.PointsMarkerMaterial(marker="diamond", color_mode="vertex", size_mode="vertex",
                                     edge_width=1.5, edge_color="#000000", aa=True, render_queue=3050))
        self.markers.visible = False
        self.scene.add(self.markers)

        # Audition decks: a square at each deck's moment, larger for the sounding one.
        self.deck_marks = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32), colors=np.zeros((1, 4), np.float32),
                         sizes=np.ones(1, np.float32)),
            gfx.PointsMarkerMaterial(marker="square", color_mode="vertex", size_mode="vertex",
                                     edge_width=2, edge_color="#ffffff", aa=True, render_queue=3060))
        self.deck_marks.visible = False
        self.scene.add(self.deck_marks)

        # Shadow voice: a triangle where it plays now, in its song's colour, tied to the playhead.
        self.shadow_mark = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMarkerMaterial(marker="triangle_up", size=17, color="#ffffff", edge_width=2,
                                     edge_color="#000000", aa=True, render_queue=3070))
        self.shadow_link = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), np.float32)),
            gfx.LineMaterial(thickness=1.5, color=(1.0, 1.0, 1.0, 0.45), alpha_mode="blend", aa=True,
                             depth_write=False, render_queue=3065))
        self.shadow_mark.visible = self.shadow_link.visible = False
        self._shadow_key = None
        self.scene.add(self.shadow_link, self.shadow_mark)

        # The walk (Walks panel): its pieces in their songs' colours, dots where they start, thin jumps.
        self.walk_line = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), np.float32), colors=np.zeros((2, 4), np.float32)),
            gfx.LineSegmentMaterial(thickness=WALK_LOOK[0], color_mode="vertex", alpha_mode="blend", aa=True,
                                    depth_write=False, render_queue=3040))
        self.walk_links = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), np.float32)),
            gfx.LineSegmentMaterial(thickness=1.0, color=(1.0, 1.0, 1.0, 0.5), alpha_mode="blend", aa=True,
                                    depth_write=False, render_queue=3035))
        self.walk_dots = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32), colors=np.zeros((1, 4), np.float32)),
            gfx.PointsMarkerMaterial(marker="circle", size=7, color_mode="vertex", edge_width=1,
                                     edge_color="#000000", aa=True, render_queue=3045))
        self.walk_line.visible = self.walk_links.visible = self.walk_dots.visible = False
        self.scene.add(self.walk_links, self.walk_line, self.walk_dots)
        # Waypoints (Ctrl+Shift+click): diamonds, joined in order by a faint line.
        self.waypoint_marks = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMarkerMaterial(marker="diamond", size=15, color="#ffd400", edge_width=2,
                                     edge_color="#000000", aa=True, render_queue=3068))
        self.waypoint_line = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), np.float32)),
            gfx.LineMaterial(thickness=1.5, color=(1.0, 0.83, 0.0, 0.5), alpha_mode="blend", aa=True,
                             depth_write=False, render_queue=3066))
        self.waypoint_marks.visible = self.waypoint_line.visible = False
        self.scene.add(self.waypoint_line, self.waypoint_marks)

        # State map: nodes, links and a ring around the playing state.
        self.state_nodes = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32), colors=np.zeros((1, 4), np.float32),
                         sizes=np.ones(1, np.float32)),
            gfx.PointsMarkerMaterial(marker="circle", color_mode="vertex", size_mode="vertex", edge_width=1.5,
                                     edge_color="#e8e8f0", alpha_mode="blend", aa=True, pick_write=True,
                                     render_queue=3020))
        self.state_links = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), np.float32), colors=np.zeros((2, 4), np.float32)),
            gfx.LineSegmentMaterial(thickness=2.5, color_mode="vertex", alpha_mode="blend", aa=True,
                                    depth_write=False, render_queue=3010))
        self.state_ring = gfx.Points(
            gfx.Geometry(positions=np.zeros((1, 3), np.float32)),
            gfx.PointsMarkerMaterial(marker="ring", size=30, color="#ffffff", edge_width=0, aa=True,
                                     render_queue=3030))
        self.state_nodes.visible = self.state_links.visible = self.state_ring.visible = False
        self.scene.add(self.state_links, self.state_nodes, self.state_ring)
        self._node_xyz: np.ndarray | None = None

        self.canvas.request_draw(self._draw)
        self.renderer.add_event_handler(self._on_pointer, "pointer_down", "pointer_up", "pointer_move")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        controls = QWidget()               # a widget, so the wrapped height is honoured
        controls.setLayout(row1)
        size_policy = controls.sizePolicy()
        size_policy.setHeightForWidth(True)
        controls.setSizePolicy(size_policy)
        layout.addWidget(controls)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(status)

        state.embeddingChanged.connect(self._on_toolbar_space)
        state.shownChanged.connect(self._on_shown)
        # Bound methods only (no lambdas): extra views are deleted when closed, and Qt then drops
        # connections to their methods automatically, but not to lambdas.
        state.currentTrackChanged.connect(self._on_current_track)
        state.positionChanged.connect(self._update_head)
        state.markersChanged.connect(self._on_markers)
        state.decksChanged.connect(self._on_decks)
        state.shadowChanged.connect(self._on_shadow)
        state.walkChanged.connect(self._on_walk)
        state.waypointsChanged.connect(self._on_waypoints)

    # --- rendering --------------------------------------------------------------------

    def _draw(self) -> None:
        t0 = time.perf_counter()
        self.renderer.render(self.scene, self.camera)
        self._frame_times.append(time.perf_counter() - t0)
        if len(self._frame_times) >= 30:
            self.fps.setText(f"render {1000 * float(np.median(self._frame_times)):.1f} ms")
            self._frame_times.clear()

    def _redraw(self) -> None:
        self.canvas.request_draw()

    def home(self) -> None:
        """Reset the camera to look at the origin from the default direction."""
        self.camera.local.position = HOME
        self.camera.look_at((0, 0, 0))
        self.controller.target = (0, 0, 0)
        self._redraw()

    # --- base space -------------------------------------------------------------------

    @property
    def emb(self):
        """This view's base space: its own choice if aligned with the toolbar's space, else the toolbar's."""
        base, name = self.state.embedding, self.space_choice
        if base is None or not name or name == base.name:
            return base
        if self._emb_cache is not None and self._emb_cache[0] is base and self._emb_cache[1] == name:
            return self._emb_cache[2]
        try:
            emb = self.state.get_embedding(name)
        except Exception:
            emb = None
        if emb is None or not emb.aligned_with(base):
            emb = base
        self._emb_cache = (base, name, emb)
        return emb

    def _settings(self) -> QSettings:
        s = QSettings()
        s.beginGroup(f"views/{self.key}")
        return s

    def _fill_space_box(self) -> None:
        base = self.state.embedding
        box = self.space_box
        box.blockSignals(True)
        box.clear()
        box.addItem(f"Toolbar ({base.name})", None)
        for name in self.state.space_names():
            try:
                if self.state.get_embedding(name).aligned_with(base):
                    box.addItem(name, name)
            except Exception:
                continue
        i = box.findData(self.space_choice) if self.space_choice else 0
        box.setCurrentIndex(max(i, 0))
        box.blockSignals(False)

    def _on_toolbar_space(self, base) -> None:
        if self.space_choice is None and self.space_box.count() == 0:
            self.space_choice = self._settings().value("space") or None   # first load
        self._emb_cache = None
        pinned = self.space_choice is not None and self.emb is not base
        self._fill_space_box()
        if pinned and self._xyz is not None:
            self._populate_axes()    # the pinned space stays; only the axis lists may change
            return
        self._on_embedding(self.emb)

    def _on_space_chosen(self, _i: int) -> None:
        self.space_choice = self.space_box.currentData()
        self._settings().setValue("space", self.space_choice or "")
        self._emb_cache = None
        if self.state.embedding is not None:
            self._on_embedding(self.emb)

    # --- axes -------------------------------------------------------------------------

    def _populate_axes(self) -> None:
        """Fill the X/Y/Z choosers with every source aligned with the base space."""
        base = self.emb
        # (text, key, group, label in the list): grouped by measures, time and space
        entries: list[tuple[str, str | None, str, str]] = [
            (MEASURES[s].label, AxisSource.of_measure(s).key(), "Measures", MEASURES[s].label) for s in SCALARS]
        entries += [("Time (s)", AxisSource.time().key(), "Time", "Time (s)"),
                    ("Time (fraction of song)", AxisSource.time(fraction=True).key(), "Time", "Fraction of song")]
        if base is not None and base.tonnetz is not None:
            entries += [(f"Tonnetz · {name}", AxisSource.of_tonnetz(i).key(),
                         "Tonnetz (circles of fifths and thirds)", name) for i, name in enumerate(TONNETZ_AXES)]
        for name in self.state.space_names():
            try:
                emb = self.state.get_embedding(name)
            except Exception:
                continue
            group = f"Space '{name}'"
            if not emb.aligned_with(base):
                entries.append((f"{group}: out of date", None, group, "Out of date: update the library"))
                continue
            for k in range(emb.coords.shape[1]):
                src = AxisSource.pc(name, k)
                entries.append((f"{name} · {describe(src, emb)}", src.key(), group, describe(src, emb)))
            for layout in ordered_layouts(emb.layouts):
                for k in range(3):
                    src = AxisSource.of_layout(name, layout, k)
                    entries.append((f"{name} · {src.short()}", src.key(), group, src.short()))
        for box in self.axis_boxes:
            current = box.currentData()
            box.blockSignals(True)
            box.clear()
            for text, key, group, label in entries:
                box.add(text, key, (group,), label, enabled=key is not None)
            i = box.findData(current) if current is not None else -1
            box.setCurrentIndex(i if i >= 0 else 0)
            box.blockSignals(False)

    def _select(self, keys: list[str]) -> bool:
        """Show the given sources on X, Y, Z. Returns False if one is unavailable."""
        idx = [box.findData(k) for box, k in zip(self.axis_boxes, keys)]
        if any(i < 0 for i in idx):
            return False
        for box, i in zip(self.axis_boxes, idx):
            box.blockSignals(True)
            box.setCurrentIndex(i)
            box.blockSignals(False)
        self._on_axes_changed()
        return True

    def set_axis(self, axis: int, key: str) -> None:
        keys = [b.currentData() for b in self.axis_boxes]
        keys[axis] = key
        self._select(keys)

    def _preset_keys(self) -> dict[str, list[str]]:
        base = self.emb
        presets = {f"PC1–3 of '{base.name}'": [AxisSource.pc(base.name, k).key() for k in range(3)]}
        for layout in ordered_layouts(base.layouts):
            presets[f"{layout_label(layout)} of '{base.name}'"] = [
                AxisSource.of_layout(base.name, layout, k).key() for k in range(3)]
        if base.tonnetz is not None:
            presets["Circle of fifths"] = [AxisSource.of_tonnetz(i).key() for i in (0, 1, 2)]
            presets["Circle of fifths over time"] = [
                AxisSource.time(fraction=True).key(), AxisSource.of_tonnetz(0).key(), AxisSource.of_tonnetz(1).key()]
            presets["Circles of thirds"] = [AxisSource.of_tonnetz(i).key() for i in (2, 3, 4)]
            presets["Circle of minor thirds over time"] = [
                AxisSource.time(fraction=True).key(), AxisSource.of_tonnetz(2).key(), AxisSource.of_tonnetz(3).key()]
            presets["Circle of major thirds over time"] = [
                AxisSource.time(fraction=True).key(), AxisSource.of_tonnetz(4).key(), AxisSource.of_tonnetz(5).key()]
        presets["Loudness · brightness · rhythmic activity"] = [
            AxisSource.of_measure(m).key() for m in ("loudness", "brightness", "onset")]
        presets["Harmony · timbre · loudness"] = [
            AxisSource.pc("harmony", 0).key(), AxisSource.pc("timbre", 0).key(),
            AxisSource.of_measure("loudness").key()]
        presets["Harmony PC1–3"] = [AxisSource.pc("harmony", k).key() for k in range(3)]
        presets["Timbre PC1–3"] = [AxisSource.pc("timbre", k).key() for k in range(3)]
        presets[f"Time · PC1 · PC2 of '{base.name}' (songs as ribbons)"] = [
            AxisSource.time(fraction=True).key(), AxisSource.pc(base.name, 0).key(), AxisSource.pc(base.name, 1).key()]
        presets["Time · loudness · brightness"] = [
            AxisSource.time(fraction=True).key(), AxisSource.of_measure("loudness").key(),
            AxisSource.of_measure("brightness").key()]
        return presets

    def _fill_presets(self) -> None:
        menu = self.presets.menu()
        menu.clear()
        if self.emb is None:
            return
        for title, keys in self._preset_keys().items():
            action = QAction(title, menu)          # the layout's measures: in the status line once chosen
            action.setEnabled(all(self.axis_boxes[0].findData(k) >= 0 for k in keys))
            action.triggered.connect(lambda _=False, keys=keys: self._select(keys))
            menu.addAction(action)

    def _on_axes_changed(self, *_):
        keys = [b.currentData() for b in self.axis_boxes]
        if self.emb is None or None in keys:
            return
        self._settings().setValue("axes", keys)
        self._rebuild()

    def _compute_xyz(self) -> None:
        base = self.emb
        sources = [AxisSource.from_key(b.currentData()) for b in self.axis_boxes]
        try:
            cols = [values(s, self.state.get_embedding, base) for s in sources]
        except ValueError as exc:
            self.legend.setText(str(exc))
            sources = [AxisSource.pc(base.name, k) for k in range(3)]
            cols = [base.coords[:, k] for k in range(3)]
        self._sources, self._cols = sources, cols
        self._scales = display_scales(sources, cols, base.silent)
        self._xyz = display_coords(sources, cols, base.silent)
        measured = quality_text(self._layout_quality(sources))
        self.quality.setText(f"layout: {measured}" if measured else "")

    def _layout_quality(self, sources: list) -> dict | None:
        """The stored measures of the layout these axes show (PC1–3, or axes 1–3 of one 3D layout of one
        space, in any order), or None for any other axes or a layout measured before measures existed."""
        if len(sources) != 3 or None in sources or len({(s.kind, s.space, s.layout) for s in sources}) != 1:
            return None
        kind = {"pc": "pca", "layout": sources[0].layout}.get(sources[0].kind)
        if kind is None or sorted(s.index for s in sources) != [0, 1, 2]:
            return None
        return self.state.project.space_info(sources[0].space, self.state.sel).get("layouts", {}).get(kind)

    # --- colours ----------------------------------------------------------------------

    def _mode(self) -> str:
        return self.color_mode.currentData()

    def _raw_values(self, mode: str) -> np.ndarray | None:
        """Per-segment values (N,) for continuous colour modes."""
        emb = self.emb
        if mode.startswith("m:"):
            return emb.scalar(mode[2:])
        if mode == "speed":
            if self._speed is None:
                # Distance moved per segment in the full base space (all components).
                d = np.zeros(emb.n_segments, np.float32)
                d[1:] = np.linalg.norm(np.diff(emb.coords, axis=0), axis=1)
                starts = emb.offsets[:-1]
                d[starts] = d[np.minimum(starts + 1, emb.n_segments - 1)]  # no jump between tracks
                d[emb.silent] = 0.0
                self._speed = d
            return self._speed
        if mode == "confidence":
            return emb.state_confidence
        return None

    def _range(self, mode: str, v: np.ndarray) -> tuple[float, float]:
        if mode not in self._ranges:
            audible = v[~self.emb.silent]
            lo, hi = np.percentile(audible if len(audible) else v, [2, 98])
            self._ranges[mode] = (float(lo), float(hi) if hi > lo else float(lo) + 1e-6)
        return self._ranges[mode]

    def _segment_colors(self, rows: slice | np.ndarray) -> np.ndarray | None:
        """(n, 4) colours of the given rows for the current mode, None for per-track modes."""
        emb, mode = self.emb, self._mode()
        if mode == "state":
            if emb.states is None:
                return None
            s = emb.states[rows]
            out = state_palette(emb.n_states)[np.maximum(s, 0)]
            out[s < 0] = SILENT_RGBA
            return out
        v = self._raw_values(mode)
        if v is None:
            return None
        lo, hi = self._range(mode, v)
        x = v[rows].astype(np.float64)
        cmap = self._plasma if mode == "speed" else self._viridis
        out = cmap.map(np.clip((x - lo) / (hi - lo), 0, 1), mode="float").astype(np.float32)
        out[emb.silent[rows]] = SILENT_RGBA
        return out

    def _on_colors_changed(self, *_):
        mode = self._mode()
        emb = self.emb
        self.colorbar.setVisible(False)
        if emb is not None:
            if mode == "confidence" and emb.state_confidence is None:
                self.legend.setText("No confidence: this space's states are k-means (refit with a GMM)")
            elif mode.startswith("m:") or mode in ("speed", "confidence"):
                lo, hi = self._range(mode, self._raw_values(mode))
                if mode.startswith("m:"):
                    fmt = lambda v, name=mode[2:]: format_value(name, v)          # noqa: E731
                elif mode == "confidence":
                    fmt = lambda v: f"{v:.0%}"                                     # noqa: E731
                else:
                    fmt = lambda v: f"{v:.3g}"                                     # noqa: E731
                self.colorbar.set_scale("plasma" if mode == "speed" else "viridis", lo, hi,
                                        self.color_mode.currentText(), fmt)
                self.colorbar.setVisible(True)
                self.legend.setText("grey = silence; values outside the scale take its end colours")
            elif mode == "time":
                self.colorbar.set_scale("viridis", 0.0, 1.0, "Time in song", lambda v: f"{v:.0%}")
                self.colorbar.setVisible(True)
                self.legend.setText("each song's path from its start to its end")
            elif mode == "state":
                self.legend.setText(f"{emb.n_states} states ({emb.settings.get('state_model', '?')}); "
                                    "grey = silence")
            else:
                self.legend.clear()
        self._rebuild_cloud()
        self._rebuild_tracks()

    # --- picking ----------------------------------------------------------------------

    def _pick(self, event) -> tuple[int, float, int] | None:
        """(track_id, seconds, global row) under the pointer, or None."""
        emb = self.emb
        info = getattr(event, "pick_info", None) or {}
        obj, vi = info.get("world_object"), info.get("vertex_index")
        if emb is None or obj is None or vi is None:
            return None
        if obj is self.cloud:
            if vi >= len(self._cloud_rows):
                return None
            row = int(self._cloud_rows[vi])
            tid = int(emb.segment_owner(np.array([row]))[0])
        else:
            tid = getattr(obj, "track_id", None)
            if tid is None:
                return None
            sl = emb.rows(tid)
            row = min(sl.start + int(vi), sl.stop - 1)
        return tid, float(emb.times[row]), row

    def _click_beat(self, hit: tuple[int, float, int]) -> None:
        """A click plays the beat clicked, alone; a second click on the same song soon after (a
        double-click) plays the song on from the first click's beat. (pygfx would report a
        double-click twice, from the canvas and from its own click counting, so it is told here.)"""
        tid, t, row = hit
        now = time.monotonic()
        last, self._last_click = self._last_click, (now, tid, t)
        if last is not None and last[1] == tid and now - last[0] <= QApplication.doubleClickInterval() / 1000:
            self._last_click = None
            self.state.request_seek(tid, last[2])
            return
        emb = self.emb
        self.state.request_excerpts([(tid, t, t + float(emb.durations[row]))])

    def _describe_row(self, row: int) -> str:
        emb = self.emb
        parts = []
        if emb.states is not None:
            s = int(emb.states[row])
            parts.append("silence" if s < 0 else f"state {s}")
        mode = self._mode()
        v = self._raw_values(mode)
        if v is not None and mode != "confidence":
            parts.append(f"{self.color_mode.currentText().lower()} {v[row]:.3g}")
        if emb.state_confidence is not None:
            parts.append(f"confidence {emb.state_confidence[row]:.0%}")
        return " · ".join(parts)

    def _node_at(self, event) -> int | None:
        info = getattr(event, "pick_info", None) or {}
        if info.get("world_object") is self.state_nodes and info.get("vertex_index") is not None:
            return int(info["vertex_index"])
        return None

    def _on_pointer(self, event) -> None:
        if event.type == "pointer_down":
            self.activated.emit()
        node = self._node_at(event) if self.state_nodes.visible else None
        if node is not None:
            info = self.state.state_info(self.emb)
            if event.type == "pointer_up" and event.button == 1 and self._down is not None:
                dx, dy = event.x - self._down[0], event.y - self._down[1]
                self._down = None
                if dx * dx + dy * dy <= CLICK_SLOP ** 2:
                    if "Shift" in getattr(event, "modifiers", ()):
                        from ..audition import DeckSpec

                        self.state.send_to_decks([DeckSpec(t, s) for t, s in
                                                  info.examples(node, prefer=self.state.current_track)],
                                                 replace=True)
                        return
                    where = info.where_to_hear(node, prefer=self.state.current_track)
                    if where is not None:
                        self.state.request_seek(*where)
                return
            if event.type == "pointer_move" and not event.buttons:
                QToolTip.showText(QCursor.pos(), info.describe(node, self.state.label) +
                                  "\n(click to hear it: in the playing song if it has it; Shift+click: "
                                  "examples in several songs on the Audition decks)", self.canvas)
                return
        if event.type == "pointer_down" and event.button == 1:
            self._down = (event.x, event.y)
        elif event.type == "pointer_up" and event.button == 1 and self._down is not None:
            dx, dy = event.x - self._down[0], event.y - self._down[1]
            self._down = None
            if dx * dx + dy * dy <= CLICK_SLOP ** 2:
                hit = self._pick(event)
                mods = getattr(event, "modifiers", ())
                if "Control" in mods:
                    hit = hit or self._nearest_on_screen(event.x, event.y)
                    if hit is not None and "Shift" in mods:
                        self.state.add_waypoint(hit[0], hit[1])
                    elif hit is not None:
                        self.state.request_walk(hit[0], hit[1])
                elif hit is not None and "Shift" in getattr(event, "modifiers", ()):
                    from ..audition import DeckSpec

                    self.state.send_to_decks([DeckSpec(hit[0], hit[1])])
                elif hit is not None:
                    self._click_beat(hit)
        elif event.type == "pointer_move" and not event.buttons:
            hit = self._pick(event)
            obj = (getattr(event, "pick_info", None) or {}).get("world_object")
            self._set_hover(getattr(obj, "track_id", None) if hit is not None else None)
            if hit is None:
                QToolTip.hideText()
            else:
                tid, t, row = hit
                where = " · ".join(f"{a} {self._axis_value(i, row)}" for i, a in enumerate("XYZ")
                                   if i < len(self._cols))
                QToolTip.showText(QCursor.pos(), f"{self.state.label(tid)}\n{_fmt_time(t)} · "
                                  f"{self._describe_row(row)}\n{where}\n"
                                  "(click to hear this beat; double-click: play on from it; Shift+click: to an "
                                  "Audition deck; Ctrl+click: "
                                  "start a walk here; Ctrl+Shift+click: a waypoint)", self.canvas)

    # --- scene building ---------------------------------------------------------------

    def _shown_tracks(self) -> list[int]:
        emb = self.emb
        if emb is None:
            return []
        ids = [t for t in self.state.shown if t in emb]
        cur = self.state.current_track
        if cur >= 0 and cur in emb and cur not in ids:
            ids.append(cur)
        return ids

    def _trajectory(self, tid: int) -> np.ndarray:
        """Display coordinates (n, 3) of a track, one point per segment as analysed (not smoothed, so
        the path only passes through real sounds); silent segments NaN if hidden."""
        if tid not in self._traj_cache:
            rows = self.emb.rows(tid)
            x = self._xyz[rows].astype(np.float32)   # a copy: silent rows become NaN below
            if self.hide_silence.isChecked():
                x[self.emb.silent[rows]] = np.nan  # NaN breaks the line
            self._traj_cache[tid] = x
        return self._traj_cache[tid]

    def _on_embedding(self, emb) -> None:
        previous = [AxisSource.from_key(b.currentData()) for b in self.axis_boxes]
        self._speed, self._ranges, self._nn = None, {}, None
        self._owner = np.repeat(emb.track_ids, np.diff(emb.offsets))
        self._populate_cloud_from(emb)
        self.state_map.setEnabled(emb.states is not None)
        self.links.setEnabled(emb.states is not None)
        self._populate_axes()
        if None in previous:
            # First load: restore last session's axes, if they still exist.
            keys = list(self._settings().value("axes") or QSettings().value("axes") or [])
            keys = [next((c for c in saved_key_candidates(k) if self.axis_boxes[0].findData(c) >= 0), k)
                    for k in keys]
        elif all(s.kind in ("pc", "layout") for s in previous) and len({(s.space, s.layout) for s in previous}) == 1:
            # The axes showed one space's components or layout: show the same of the new base (its
            # components if it has not that layout).
            layout = previous[0].layout if previous[0].kind == "layout" and previous[0].layout in emb.layouts else ""
            keys = [(AxisSource.of_layout(emb.name, layout, s.index) if layout
                     else AxisSource.pc(emb.name, s.index)).key() for s in previous]
        else:
            keys = [b.currentData() for b in self.axis_boxes]  # mixed choice: keep it
        if len(keys) != 3 or not self._select(keys):
            self._select([AxisSource.pc(emb.name, k).key() for k in range(3)])
        self._on_colors_changed()
        self.home()

    def _rebuild(self, *_):
        if self.emb is None:
            return
        self._traj_cache.clear()
        self._compute_xyz()
        self._rebuild_axes()
        self._rebuild_cloud()
        self._rebuild_tracks()
        self._update_markers()
        self._on_decks(self.state.decks)
        self._shadow_key = None
        self._update_shadow()
        self._update_walk()
        self._update_waypoints()
        self._update_state_map()

    def _on_shown(self, _ids) -> None:
        if self.cloud_from.currentData() == "selected":
            self._rebuild_cloud()
        self._rebuild_tracks()

    def _rebuild_axes(self) -> None:
        self.axes.clear()
        captions = []
        length = 4.0
        mixed = len({s.space for s in self._sources if s.kind in ("pc", "layout")}) > 1 or \
            any(s.kind in ("measure", "time", "tonnetz") for s in self._sources)
        for i, src in enumerate(self._sources):
            end = np.zeros(3, np.float32)
            end[i] = length
            self.axes.add(gfx.Line(gfx.Geometry(positions=np.array([-end, end])),
                                   gfx.LineMaterial(thickness=1, color=(0.5, 0.5, 0.55, 0.6))))
            captions.append(Label(tuple(float(v) for v in end * 1.05), _caption(src, mixed), "#aaaab4", 14,
                                  priority=10))
            ticks = self._ticks(i, length)
            if ticks:
                pos = np.zeros((len(ticks), 3), np.float32)
                pos[:, i] = [p for p, _ in ticks]
                self.axes.add(gfx.Points(gfx.Geometry(positions=pos),
                                         gfx.PointsMarkerMaterial(size=5, color=(0.6, 0.6, 0.66, 0.9),
                                                                  marker="circle", edge_width=0, aa=True)))
                # Beside the upright axis; under the others, a little to the right so the slanted line
                # does not run through the text.
                anchor = "middle-left" if i == 2 else "top-left"
                pad = "  " if i == 2 else " "
                captions += [Label(tuple(float(v) for v in q), pad + text, "#8c8c96", 11, anchor=anchor,
                                   optional=True) for q, (_, text) in zip(pos, ticks)]
        self.canvas.set_labels(captions)
        self._redraw()

    def _ticks(self, axis: int, length: float) -> list[tuple[float, str]]:
        """Ticks of an axis with units: (position on screen, label), within the data and the drawn axis."""
        if axis >= len(self._sources) or axis >= len(self._scales):
            return []
        src, col = self._sources[axis], self._cols[axis]
        centre, spread = self._scales[axis]
        audible = col[~self.emb.silent] if (~self.emb.silent).any() else col
        audible = audible[np.isfinite(audible)]
        if not len(audible):
            return []
        lo, hi = np.percentile(audible, [0, 100] if src.kind == "time" else [0.5, 99.5])   # a song's ends count
        lo, hi = max(lo, centre - length * spread), min(hi, centre + length * spread)
        return [((v - centre) / spread, text) for v, text in axis_ticks(src, float(lo), float(hi))]

    def _axis_value(self, axis: int, row: int) -> str:
        """An axis's value at a segment, in its units ('−14 dB', 'E3', '1:05', 'PC2 +0.83')."""
        src, v = self._sources[axis], float(self._cols[axis][row])
        if src.kind == "measure":
            return format_value(src.measure, v)
        if src.kind == "time":
            return f"{v:.0%}" if src.index else _fmt_time(v)
        return f"{src.short()} {v:+.2f}"

    def _rebuild_cloud(self, *_):
        emb = self.emb
        self._similar_row = -1
        if emb is None or self._xyz is None or not self.cloud_check.isChecked() or emb.silent.all():
            self.cloud.visible = self.similar.visible = False
            self._redraw()
            return
        keep = ~emb.silent                      # silence would only add far-away outliers
        chosen = self._cloud_tracks()
        if chosen is not None:
            keep &= np.isin(self._owner, chosen)
        audible = np.flatnonzero(keep)
        if not len(audible):
            self.cloud.visible = self.similar.visible = False
            self._redraw()
            return
        n = min(self.cloud_size.value(), len(audible))
        rows = np.sort(np.random.default_rng(0).choice(audible, size=n, replace=False))
        if not np.array_equal(rows, self._cloud_rows) or self._nn is None:
            self._cloud_rows = rows
            self._nn = NearestNeighbors().fit(emb.coords[rows])
        geometry = {"positions": self._xyz[rows]}
        colors = self._segment_colors(rows)
        alpha = float(np.clip(3000.0 / n, 0.04, 0.35))
        if colors is not None:
            colors[:, 3] = np.minimum(colors[:, 3], alpha * 1.6)
            geometry["colors"] = colors
            self.cloud.material.color_mode = "vertex"
        else:
            self.cloud.material.color_mode = "uniform"
            self.cloud.material.color = (0.55, 0.6, 0.7, alpha)
        self.cloud.geometry = gfx.Geometry(**geometry)
        self.cloud.visible = True
        self._update_similar(force=True)
        self._redraw()

    def _populate_cloud_from(self, emb) -> None:
        current = self.cloud_from.currentData() or self._settings().value("cloud_from")
        box = self.cloud_from
        box.blockSignals(True)
        box.clear()
        box.add("Cloud: all songs", "all")
        box.add("Cloud: checked songs", "selected")
        self._cloud_groups = add_song_groups(box, self.state.project.tracks(), emb.track_ids)
        i = box.findData(current) if current else -1
        box.setCurrentIndex(max(i, 0))
        box.blockSignals(False)

    def _on_cloud_from(self, _index: int) -> None:
        if self.cloud_from.currentData() is not None:
            self._settings().setValue("cloud_from", self.cloud_from.currentData())
        self._rebuild_cloud()

    def _cloud_tracks(self) -> list[int] | None:
        key = self.cloud_from.currentData()
        if key in (None, "all"):
            return None
        if key == "selected":
            return [t for t in self.state.shown if t in self.emb]
        return self._cloud_groups.get(key, [])

    # --- state map --------------------------------------------------------------------

    def _update_state_map(self) -> None:
        info = self.state.state_info(self.emb) if self.state_map.isChecked() else None
        if info is None or self._xyz is None:
            self.state_nodes.visible = self.state_links.visible = self.state_ring.visible = False
            self._node_xyz = None
            self._redraw()
            return
        emb = self.emb
        keep = (emb.states >= 0) & np.isfinite(self._xyz).all(axis=1)
        k = info.n
        counts = np.bincount(emb.states[keep], minlength=k)
        xyz = np.zeros((k, 3))
        for d in range(3):
            xyz[:, d] = np.bincount(emb.states[keep], weights=self._xyz[keep, d], minlength=k)
        used = counts > 0
        xyz[used] /= counts[used, None]
        xyz[~used] = np.nan
        self._node_xyz = xyz.astype(np.float32)
        colors = state_palette(k).copy()
        colors[:, 3] = 0.85
        sizes = (6 + 16 * np.sqrt(info.shares / max(info.shares.max(), 1e-9))).astype(np.float32)
        self.state_nodes.geometry = gfx.Geometry(positions=self._node_xyz, colors=colors, sizes=sizes)
        self.state_nodes.visible = True

        n_links = self.links.value()
        segs, cols = [], []
        for s in range(k):
            for j, p in info.next_states(s, n_links):
                if used[s] and used[j]:
                    segs += [xyz[s], xyz[j]]
                    a = float(np.clip(0.25 + p, 0.3, 1.0))
                    cols += [(*colors[s][:3], 0.2), (*colors[j][:3], a)]
        if segs:
            self.state_links.geometry = gfx.Geometry(positions=np.array(segs, np.float32),
                                                     colors=np.array(cols, np.float32))
        self.state_links.visible = bool(segs)
        self._update_ring()
        self._redraw()

    def _update_ring(self) -> None:
        if self._node_xyz is None:
            self.state_ring.visible = False
            return
        row = self._current_row()
        s = int(self.emb.states[row]) if row >= 0 else -1
        if s < 0 or not np.isfinite(self._node_xyz[s]).all():
            self.state_ring.visible = False
            return
        rp = self.state_ring.geometry.positions
        rp.data[0] = self._node_xyz[s]
        rp.update_full()
        self.state_ring.material.size = float(self.state_nodes.geometry.sizes.data[s]) + 10
        self.state_ring.visible = True

    def save_image(self, path: str) -> bool:
        """Save what the 3D view shows (at its current size) as an image file."""
        self.renderer.render(self.scene, self.camera)
        return image_with_labels(self.canvas, self.renderer.snapshot()[:, :, :4]).save(path)

    def _rebuild_tracks(self) -> None:
        self.tracks.clear()
        self._track_objs.clear()
        emb = self.emb
        if emb is None or self._xyz is None:
            return
        mode = self._mode()
        style = self.lines.currentData()
        for tid in self._shown_tracks():
            x = self._trajectory(tid)
            if len(x) < 2:
                continue
            base = self.state.color(tid)
            rows = emb.rows(tid)
            times = emb.times[rows]
            duration = float(times[-1] + emb.durations[rows.stop - 1])
            if mode == "time":                     # the share of the song's time at each beat's start
                share = np.clip(times / duration, 0.0, 1.0) if duration > 0 else np.linspace(0, 1, len(x))
                colors = self._viridis.map(share, mode="float").astype(np.float32)
            else:
                colors = self._segment_colors(rows)
                if colors is None:
                    colors = np.tile(np.float32(_rgba(base)), (len(x), 1))
            line = dots = None
            if style != "off":
                line = gfx.Line(gfx.Geometry(positions=x.copy(), colors=colors.copy()),
                                gfx.LineMaterial(thickness=2.0, color_mode="vertex", alpha_mode="blend",
                                                 depth_write=False, aa=True, pick_write=True))
                dots = gfx.Points(gfx.Geometry(positions=x.copy(), colors=colors.copy()),
                                  gfx.PointsMaterial(size=4.0, color_mode="vertex", alpha_mode="blend",
                                                     depth_write=False, aa=True, pick_write=True))
                line.track_id = dots.track_id = tid       # (a dot picks as its line's vertex)
                self.tracks.add(line, dots)
            self._track_objs[tid] = _Trajectory(line, dots, x, colors, times, duration)
        self._style_tracks()
        self._update_head(self.state.position)

    def _show_line_options(self) -> None:
        window = self.lines.currentData() == "window"
        self.others.setVisible(window)
        self.window.setVisible(window)

    def _on_lines_changed(self, *_):
        s = self._settings()
        s.setValue("lines", self.lines.currentData())
        s.setValue("lines_others", self.others.currentData())
        s.setValue("lines_window", self.window.value())
        self._show_line_options()
        self._rebuild_tracks()

    def _set_hover(self, tid: int | None) -> None:
        if tid not in self._track_objs:
            tid = None
        if tid != self._hover_tid:
            self._hover_tid = tid
            self._style_tracks()
            self._redraw()

    def _lead(self) -> int | None:
        """The trajectory drawn strongest: the playing song's, or the only one shown."""
        cur = self.state.current_track
        if cur in self._track_objs:
            return cur
        return next(iter(self._track_objs)) if len(self._track_objs) == 1 else None

    def _window_centre(self, tid: int) -> float | None:
        """Around playhead: the song time at the centre of a track's stretch; None = whole line."""
        cur = self.state.current_track
        if self.lines.currentData() != "window":
            return None
        pos = self.state.position
        if cur not in self._track_objs:     # no song in the player: every path at the playhead's time
            return pos
        if tid == cur:
            return pos
        how = self.others.currentData()
        if how == "seconds":
            return pos
        if how == "percent":
            return pos / max(self._track_objs[cur].duration, 1e-6) * self._track_objs[tid].duration
        if how == "off":
            return HIDDEN
        return None

    def _style_tracks(self) -> None:
        """Give each line its thickness and opacity (and, around the playhead, its stretch)."""
        style = self.lines.currentData()
        if style == "off":
            return
        lead = self._lead()
        half = float(self.window.value())
        for tid, tr in self._track_objs.items():
            # Hovered: solid, as much of it as is drawn (around the playhead, its stretch only).
            centre = self._window_centre(tid)
            if tid == self._hover_tid:
                look = HOVER
            elif centre is not None:
                look = WINDOW_LOOK[0 if tid == lead else 1]
            elif self.lines.currentData() == "window" and tid != lead:
                look = WINDOW_WHOLE
            else:
                look = LINE_LOOK[0 if tid == lead else 1]
            n = len(tr.x)
            if centre is None:
                lo, hi = 0, n
            else:   # rows whose start lies within the stretch, plus the one sounding at its start
                lo = max(int(np.searchsorted(tr.times, centre - half, side="right")) - 1, 0)
                hi = int(np.searchsorted(tr.times, centre + half, side="right"))
                if centre < 0 or centre > tr.duration:
                    lo = hi = 0
            key = (look, lo, hi)
            if key == tr.key:
                continue
            tr.key = key
            geo = tr.line.geometry
            geo.colors.data[:] = tr.rgba
            if centre is None:
                geo.colors.data[:, 3] = look[1]
                geo.positions.data[:] = tr.x
            else:
                fade = np.clip(1.0 - np.abs(tr.times - centre) / half, 0.0, 1.0) ** WINDOW_FADE
                geo.colors.data[:, 3] = look[1] * np.maximum(fade, 0.15)
                geo.positions.data[:] = np.nan     # NaN vertices are not drawn (nor picked)
                geo.positions.data[lo:hi] = tr.x[lo:hi]
            geo.colors.update_full()
            geo.positions.update_full()
            tr.line.material.thickness = look[0]
            dots = tr.dots.geometry                     # the beats: the line's vertices, standing out
            dots.positions.data[:] = geo.positions.data
            dots.colors.data[:] = geo.colors.data
            alpha = geo.colors.data[:, 3]
            dots.colors.data[:, 3] = np.where(alpha > 0, np.minimum(DOT_ALPHA + DOT_GAIN * alpha, 1.0), 0.0)
            dots.colors.update_full()
            dots.positions.update_full()
            tr.dots.material.size = look[0] + DOT_WIDER

    def _on_current_track(self, _tid: int) -> None:
        self._rebuild_tracks()

    def _on_markers(self, _markers) -> None:
        self._update_markers()

    def _update_markers(self) -> None:
        """Mark the source passage and its matches (rows of the current space)."""
        markers, emb = self.state.markers, self.emb
        if not markers or emb is None or self._xyz is None or not self.passages_check.isChecked():
            self.markers.visible = False
            self._redraw()
            return
        source, matches = markers
        rows = np.array([source, *matches], dtype=np.int64)
        rows = rows[(rows >= 0) & (rows < len(self._xyz))]
        if not len(rows):
            self.markers.visible = False
            self._redraw()
            return
        owners = emb.segment_owner(rows)
        colors = np.array([_rgba(self.state.color(int(t))) for t in owners], np.float32)
        sizes = np.full(len(rows), 13, np.float32)
        if rows[0] == source:
            colors[0] = (1, 1, 1, 1)
            sizes[0] = 18
        self.markers.geometry = gfx.Geometry(positions=self._xyz[rows].astype(np.float32), colors=colors,
                                             sizes=sizes)
        self.markers.visible = True
        self._redraw()

    def _on_decks(self, decks) -> None:
        """Mark where each Audition deck is (rows of this view's space)."""
        emb = self.emb
        marks = [(tid, t, on) for tid, t, on in decks] if emb is not None and self._xyz is not None else []
        marks = [(tid, emb.segment_at(tid, t), on) for tid, t, on in marks if tid in emb]
        if not marks:
            if self.deck_marks.visible:
                self.deck_marks.visible = False
                self._redraw()
            return
        rows = np.array([r for _, r, _ in marks], dtype=np.int64)
        pos = self._xyz[rows].astype(np.float32)
        colors = np.array([_rgba(self.state.color(int(t))) for t, _, _ in marks], np.float32)
        sizes = np.array([20 if on else 13 for _, _, on in marks], np.float32)
        geo = self.deck_marks.geometry
        if geo.positions.data.shape == pos.shape:
            geo.positions.data[:] = pos
            geo.colors.data[:] = colors
            geo.sizes.data[:] = sizes
            for buf in (geo.positions, geo.colors, geo.sizes):
                buf.update_full()
        else:
            self.deck_marks.geometry = gfx.Geometry(positions=pos, colors=colors, sizes=sizes)
        self.deck_marks.visible = True
        self._redraw()

    def _on_walk(self) -> None:
        self._update_walk()
        self._redraw()

    def _on_waypoints(self) -> None:
        self._update_waypoints()
        self._redraw()

    def _update_waypoints(self) -> None:
        """Mark the waypoints of this view's space (with the walk drawn)."""
        emb, xyz = self.emb, self._xyz
        pts = []
        if emb is not None and xyz is not None and self.walk_check.isChecked():
            for tid, t in self.state.waypoints:
                if tid in emb:
                    p = xyz[emb.segment_at(tid, t)]
                    if np.isfinite(p).all():
                        pts.append(p)
        if pts:
            pts = np.array(pts, np.float32)
            self.waypoint_marks.geometry = gfx.Geometry(positions=pts)
            if len(pts) > 1:
                self.waypoint_line.geometry = gfx.Geometry(positions=pts)
        self.waypoint_marks.visible = bool(len(pts))
        self.waypoint_line.visible = len(pts) > 1

    def _on_passages_check(self, on: bool) -> None:
        self._settings().setValue("passages", on)
        self._update_markers()

    def _on_walk_check(self, on: bool) -> None:
        self._settings().setValue("walk", on)
        self._update_waypoints()
        self._on_walk()

    def _update_walk(self) -> None:
        """Draw the walk's pieces played so far (moments mapped into this view's space)."""
        emb, xyz = self.emb, self._xyz
        pieces = self.state.walk[:self.state.walk_index + 1][-WALK_PIECES:] if self.walk_check.isChecked() else []
        segs, cols, links, dots, dot_cols = [], [], [], [], []
        prev = None                                   # the last point drawn of the piece before
        for tid, t0, t1 in pieces:
            if emb is None or xyz is None or tid not in emb:
                prev = None
                continue
            a, b = emb.segment_at(tid, t0), emb.segment_at(tid, max(t0, t1 - 1e-3))
            pts = xyz[a:b + 1].astype(np.float32)
            good = np.isfinite(pts).all(axis=1)
            if not good.any():
                continue
            color = np.array(_rgba(self.state.color(tid)), np.float32)
            line_color = np.array([*color[:3], WALK_LOOK[1]], np.float32)
            pair_ok = good[:-1] & good[1:]
            if pair_ok.any():
                seg = np.stack([pts[:-1][pair_ok], pts[1:][pair_ok]], axis=1).reshape(-1, 3)
                segs.append(seg)
                cols.append(np.tile(line_color, (len(seg), 1)))
            first, last = pts[np.argmax(good)], pts[len(good) - 1 - np.argmax(good[::-1])]
            dots.append(first)
            dot_cols.append(color)
            if prev is not None:
                links.append(np.stack([prev, first]))
            prev = last
        if segs:
            self.walk_line.geometry = gfx.Geometry(positions=np.concatenate(segs), colors=np.concatenate(cols))
        if links:
            self.walk_links.geometry = gfx.Geometry(positions=np.concatenate(links).astype(np.float32))
        if dots:
            self.walk_dots.geometry = gfx.Geometry(positions=np.array(dots, np.float32),
                                                   colors=np.array(dot_cols, np.float32))
        self.walk_line.visible, self.walk_links.visible, self.walk_dots.visible = bool(segs), bool(links), bool(dots)

    def _nearest_on_screen(self, x: float, y: float):
        """The audible beat drawn nearest to a point of the canvas (logical pixels): (track, time, row)."""
        emb, xyz = self.emb, self._xyz
        if emb is None or xyz is None:
            return None
        rows = np.flatnonzero(~np.asarray(emb.silent, bool) & np.isfinite(xyz).all(axis=1))
        if not len(rows):
            return None
        w, h = self.canvas.get_logical_size()
        scr = project(self.camera, xyz[rows], w, h)
        d = np.hypot(scr[:, 0] - x, scr[:, 1] - y)
        d[~np.isfinite(d)] = np.inf
        i = int(np.argmin(d))
        if not np.isfinite(d[i]):
            return None
        row = int(rows[i])
        return int(emb.segment_owner(np.array([row]))[0]), float(emb.times[row]), row

    def _on_shadow(self, _shadow) -> None:
        if self._update_shadow():
            self._redraw()

    def _update_shadow(self) -> bool:
        """Place the shadow's mark (and its link to the playhead); true if anything changed."""
        emb, shadow = self.emb, self.state.shadow
        row = -1
        if shadow is not None and emb is not None and self._xyz is not None and shadow[0] in emb:
            row = emb.segment_at(shadow[0], shadow[1])
        head = self.head.geometry.positions.data[0].copy() if self.head.visible else None
        key = (row, None if head is None else tuple(head))
        if key == self._shadow_key:
            return False
        self._shadow_key = key
        if row < 0 or not np.isfinite(self._xyz[row]).all():
            changed = self.shadow_mark.visible or self.shadow_link.visible
            self.shadow_mark.visible = self.shadow_link.visible = False
            return changed
        at = self._xyz[row].astype(np.float32)
        geo = self.shadow_mark.geometry.positions
        geo.data[0] = at
        geo.update_full()
        self.shadow_mark.material.color = _rgba(self.state.color(int(shadow[0])))
        self.shadow_mark.visible = True
        if head is not None:
            link = self.shadow_link.geometry.positions
            link.data[0], link.data[1] = head, at
            link.update_full()
        self.shadow_link.visible = head is not None
        return True

    # --- playback ---------------------------------------------------------------------

    def _current_row(self) -> int:
        emb, tid = self.emb, self.state.current_track
        if emb is None or tid < 0 or tid not in emb:
            return -1
        return emb.segment_at(tid, self.state.position)

    def _update_similar(self, force: bool = False) -> None:
        """Light up the cloud points nearest (in the full base space) to the playing segment."""
        emb, row = self.emb, self._current_row()
        show = (self.similar_check.isChecked() and self.cloud.visible and row >= 0 and self._nn is not None
                and not emb.silent[row])
        if not show:
            if self.similar.visible:
                self.similar.visible = False
                self._redraw()
            self._similar_row = -1
            return
        if row == self._similar_row and not force:
            return
        self._similar_row = row
        k = min(SIMILAR, len(self._cloud_rows))
        _, idx = self._nn.kneighbors(emb.coords[row:row + 1], n_neighbors=k)
        pos = self.similar.geometry.positions
        pos.data[:] = np.nan
        pos.data[:k] = self._xyz[self._cloud_rows[idx[0]]]
        pos.update_full()
        self.similar.visible = True

    def _update_head(self, seconds: float) -> None:
        emb, tid = self.emb, self.state.current_track
        if emb is None or self._xyz is None or tid < 0 or tid not in emb:
            self.head.visible = False
            self._update_similar()
            self._update_ring()
            self._update_shadow()
            self._redraw()
            return
        if self.lines.currentData() == "window":
            self._style_tracks()
        x = self._trajectory(tid)
        i = emb.segment_at(tid, seconds) - emb.rows(tid).start
        head = x[i]

        if np.isfinite(head).all():
            hp = self.head.geometry.positions
            hp.data[0] = head
            hp.update_full()
            self.head.visible = True
            if self.follow.isChecked():
                target = np.asarray(self.controller.target, dtype=np.float64)
                step = (head - target) * FOLLOW
                self.controller.target = tuple(target + step)
                self.camera.local.position = tuple(np.asarray(self.camera.local.position) + step)
        else:
            self.head.visible = False  # inside a hidden silent passage

        self._update_similar()
        self._update_ring()
        self._update_shadow()
        self._redraw()
