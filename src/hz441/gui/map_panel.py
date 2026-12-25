"""The Map panel (M13): every song of the selection as one point, placed by a perspective.

- **Map** layout: the main directions in which the songs differ for the ticked measures (PCA of the
  song summaries, `analysis/songmap.py`); axes named from their strongest statistics; optional
  arrows (each statistic points where songs high in it lie; length = how well the map shows it);
  the status line gives the coverage.
- **UMAP, densMAP, PaCMAP, t-SNE** (M25): the songs placed so that each keeps its nearest songs
  (`songmap.layout_points`), fitted on the full perspective, started from and turned onto the PCA
  map; the status line says how faithful the map is (neighbours kept, distance correlations), for
  the PCA map too. Placed at once up to `BACKGROUND_POINTS` points (the PCA map's measures up to
  `PCA_BACKGROUND`), in a background job above (and
  the session's first UMAP or densMAP, while umap-learn compiles); the last few maps are kept
  (`CACHE`), keyed by their content.
- **Axes** layout: x and y are statistics chosen by the user, in real units (ticks in Hz, dB…),
  with optional 10th–90th percentile ranges and lines at the selection's medians.

Both layouts exist in 2D (pyqtgraph) and 3D (pygfx, `scene3d.py`): in 3D the Map layout shows the
three main directions, the Axes layout a third statistic on Z (each axis scaled to the box), with
drop lines to the floor and buttons to look down each axis.

Hover a song for its name and values; click to focus it, double-click to play it, Shift+click to
send it to the Audition decks. Summaries are computed in a background job when many are missing.

**Points** (M23): songs, or *sections*: every labelled part of at least 8 audible beats of the
selection's songs in the current space (`analysis.form`), named "Song [B]", placed by the mean of
its beats' coordinates (*sound*) or by that mean minus its song's (*role*: louder, brighter… than
the rest of its song), laid out as songs are (the PCA map or a neighbour layout; 2D, 3D, the distance matrix),
coloured and grouped as songs are, also by song or by part letter. Double-click plays a section,
Shift+click puts it on a deck; the nearest sections are listed.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
from scipy.spatial import cKDTree
import pygfx as gfx
import pyqtgraph as pg
from PySide6.QtCore import QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QIcon, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGraphicsPolygonItem, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMenu, QPushButton, QSpinBox, QSplitter, QStackedWidget,
                               QToolButton, QToolTip, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)
from shiboken6 import isValid

from ..analysis.form import FORM_LABELS, FORM_MEASURES, FORM_TIPS, form_values
from ..analysis.profiles import Profiles
from ..analysis.song_stats import BY_KEY as SONG_STATS, KEYS as SONG_STAT_KEYS
from ..audition import MAX_DECKS
from ..analysis.form import song_sections
from ..analysis.songmap import (GROUPINGS, ITEM_LABELS, ITEMS, MAX_MATRIX, MIN_POINTS, MISSING, PRESETS,
                                SONG_LAYOUTS, Column, SongMap, distance_matrix, group_songs, histograms_for,
                                layout_points, map_quality, nearest, outline, outline3d, perspective_matrix,
                                placed_map, song_map)
from ..embedding.layout_quality import describe as describe_quality
from ..embedding.layouts import LAYOUTS
from ..progress import report
from ..analysis.states import state_histograms
from ..embedding.measures import SCALARS
from .colorbar import ColorBar
from .flow_layout import FlowLayout, pair
from .labels3d import Label, _Prepared, paint_labels
from .layout import str_list
from .persist import remember
from .picker import LABEL, PATH, PickerCombo
from .plot_names import label_rows
from .plot_style import frame, limit
from .state import TRACK_COLORS, AppState

MAX_DIRECT = 100        # more missing summaries than this: compute them in a background job
BASE_COLOR = "#8aa4c8"
PAD = 0.06              # margin around the songs, as a share of their extent
FORM_KEYS = tuple(f"form.{k}" for k in FORM_MEASURES)   # per song in the current space (`analysis.form`)
SONGSTAT_KEYS = tuple(f"songstat.{k}" for k in SONG_STAT_KEYS)   # per song in the current space (Statistics)
EXTRA_AXES = ("harmony.clarity", "harmony.0", "tempo", "duration", "year") + FORM_KEYS + SONGSTAT_KEYS
MISSING_COLOR = "#77777f"
STAT_CMAP = "viridis"
NEAREST = 12            # songs in the nearest list
MAX_NAMED = 120         # the matrix names its rows up to this many songs
BG_RGB = np.array([0x12, 0x12, 0x16]) / 255
POINTS = {"songs": "Songs", "sections": "Sections (sound)", "roles": "Sections (role)"}
SECTION_GROUPS = {"song": "Song", "label": "Part letter"}     # groupings of sections only
BACKGROUND_POINTS = 300     # more points than this: a neighbour layout is computed in a background job (t-SNE
                            # takes about 1 s for 500 songs in 3D on a fast core, twice that on a slower one)
PCA_BACKGROUND = 2_000      # … and the PCA map's measures (milliseconds for a few hundred points)
CACHE = 8                   # layouts kept in memory, keyed by their content
SIDE_WIDTH = 230            # starting width of the side column (groups, nearest songs)
POINT_SIZES = (3.0, 8.0)    # the automatic point size's range in pixels (8: the size before it adapted)
SIZE_GAP = 0.6              # automatic size: this share of the median gap between neighbouring points
CHECKED_EXTRA = 3.0         # checked songs drawn this much larger
ARROWS_TIP = "Each statistic points to where songs high in it lie; the longer the arrow, the better the map shows it"


def _axis_keys() -> list[str]:
    keys = [f"{s}.{q}" for s in SCALARS for q in ("median", "p10", "p90")]
    return keys + list(EXTRA_AXES)


MEASURES_GROUP = "Sound measures"


def _stat_path(key: str, text: str) -> tuple[str, ...]:
    """The groups an axis or colour entry is listed under (`text`: its label, e.g. "Loudness, median")."""
    if key in FORM_KEYS:
        return ("Form (current space)",)
    if key in SONGSTAT_KEYS:
        return ("Song statistics", SONG_STATS[key[9:]].group)
    if key.startswith("harmony."):
        return ("Harmony",)
    if key in ("tempo", "duration", "year"):
        return ("Song",)
    return (MEASURES_GROUP, text.split(", ")[0] if ", " in text else key.split(".")[0])


def _stat_short(key: str, text: str) -> str:
    """How an entry reads inside its groups: "median" under Sound measures › Loudness."""
    if key in FORM_KEYS:
        return FORM_LABELS[key[5:]]
    if key in SONGSTAT_KEYS:
        return SONG_STATS[key[9:]].label
    if _stat_path(key, text)[0] == MEASURES_GROUP and ", " in text:
        return text.split(", ", 1)[1]
    return text


class _ValueAxis(pg.AxisItem):
    """An axis whose tick labels are a statistic's values in its unit (`fmt`), or plain numbers."""

    def __init__(self, orientation: str):
        super().__init__(orientation)
        self.fmt = None
        self.enableAutoSIPrefix(False)

    def tickStrings(self, values, scale, spacing):  # noqa: N802 - pyqtgraph API
        if self.fmt is None:
            return super().tickStrings(values, scale, spacing)
        return [self.fmt(v) for v in values]


class _Hull(QGraphicsPolygonItem):
    """A group's outline; double-click shows the group's songs."""

    def __init__(self, polygon: QPolygonF, color: QColor, on_double, opacity: float = 0.15):
        super().__init__(polygon)
        fill = QColor(color)
        fill.setAlphaF(opacity)
        self.setBrush(QBrush(fill))
        pen = QPen(color, 1.5)
        pen.setCosmetic(True)
        self.setPen(pen)
        self._on_double = on_double

    def mouseClickEvent(self, ev):  # noqa: N802 - pyqtgraph API
        if ev.double():
            self._on_double()
            ev.accept()


class _PickViewBox(pg.ViewBox):
    """A ViewBox where Ctrl+drag draws a rectangle that picks songs (instead of panning)."""

    sigPicked = Signal(object)      # QRectF in data coordinates

    def mouseDragEvent(self, ev, axis=None):  # noqa: N802 - pyqtgraph API
        if ev.button() != Qt.MouseButton.LeftButton or not (ev.modifiers() & Qt.KeyboardModifier.ControlModifier):
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        if ev.isFinish():
            self.rbScaleBox.hide()
            rect = QRectF(self.mapToView(ev.buttonDownPos()), self.mapToView(ev.pos())).normalized()
            self.sigPicked.emit(rect)
        else:
            self.updateScaleBox(ev.buttonDownPos(), ev.pos())


class _StayOpenMenu(QMenu):
    """A menu whose tick boxes can be toggled several times without it closing."""

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt API
        action = self.activeAction()
        if action is not None and action.isCheckable() and action.isEnabled():
            action.trigger()
            return
        super().mouseReleaseEvent(event)


class _NameLayer(pg.GraphicsObject):
    """Song names in the 2D map, painted in screen pixels over the plot: those that would overlap a
    name painted before them (focused, then checked songs first) are left out."""

    def __init__(self):
        super().__init__()
        self._prepared = _Prepared([])
        self.setZValue(20)

    def set_labels(self, labels: list[Label]) -> None:
        self._prepared = _Prepared(labels)
        self.update()

    def boundingRect(self):  # noqa: N802 - Qt API
        r = self.viewRect()
        return r if r is not None else QRectF()

    def viewRangeChanged(self):  # noqa: N802 - pyqtgraph API
        self.prepareGeometryChange()
        self.update()

    def paint(self, painter, *_args):
        prep = self._prepared
        if not len(prep.labels):
            return
        t = painter.transform()                              # data → device pixels
        x, y = prep.pos[:, 0], prep.pos[:, 1]
        screen = np.column_stack([t.m11() * x + t.m21() * y + t.dx(), t.m12() * x + t.m22() * y + t.dy()])
        device = painter.device()
        painter.save()
        painter.resetTransform()
        paint_labels(painter, prep, screen, device.width(), device.height())
        painter.restore()


def auto_point_size(pixels: np.ndarray) -> float:
    """Point diameter for points at `pixels` (n, 2) on screen: `SIZE_GAP` × the median distance from
    each point to its nearest neighbour, within `POINT_SIZES`. It follows how crowded the points look,
    not how many there are: UMAP packs the same songs about three times tighter than t-SNE, and
    zooming in spreads them, so they grow."""
    pixels = pixels[np.isfinite(pixels).all(axis=1)]
    if len(pixels) < 2:
        return POINT_SIZES[1]
    gaps, _ = cKDTree(pixels).query(pixels, k=2)
    return float(np.clip(SIZE_GAP * np.median(gaps[:, 1]), *POINT_SIZES))


class MapPanel(QWidget):
    _umap_ready = False     # umap-learn compiles its code on first use (about 5 s): that first fit goes to a job

    def __init__(self, state: AppState, jobs, key: str = "map", parent=None):
        super().__init__(parent)
        self.key = key                          # settings group of this panel ("map", "map2", …)
        self.state = state
        self.jobs = jobs
        self.profiles: Profiles | None = None
        self.ids = np.zeros(0, np.int64)
        self.pos = np.zeros((0, 2))
        self.map: SongMap | None = None         # the map shown (the PCA map, or a neighbour layout's)
        self._pca_map: SongMap | None = None
        self.quality: dict | None = None        # how faithful the map shown is (`map_quality`)
        self._layouts: OrderedDict = OrderedDict()   # (method, dims, shape, digest) -> (coords, quality)
        self._pending: set = set()              # keys being computed in a background job
        self._want = None                       # the key the panel waits for
        self._note = ""                         # why the map shown is not the one asked for
        self._x: np.ndarray | None = None
        self._sections = None                   # analysis.form.Sections in a sections mode, else None
        self._song_rows = np.zeros(0, np.int64)   # each point's row in the summaries (sections)
        self._focused_row = -1                  # the section clicked last (its song is the focus)
        self._playing = -1                      # the section marked as playing
        self._loading = False
        self._dirty = True
        self._hover = -1
        s = QSettings()
        saved = s.value(f"{self.key}/items")
        self.items = set(str_list(saved)) if saved is not None else set(PRESETS["Everything"])

        # --- controls ---
        row = FlowLayout()
        self.points_box = QComboBox()
        for k, label in POINTS.items():
            self.points_box.addItem(label, k)
        self.points_box.setToolTip("What the points are: songs, or sections of songs (their labelled parts, "
                                   "A B A B C B).\nSections (sound): placed by how they sound.\n"
                                   "Sections (role): by how they sound beside the rest of their song (louder, "
                                   "brighter…), so the same role in different songs lies together.")
        self.points_box.setCurrentIndex(max(0, self.points_box.findData(s.value(f"{self.key}/points", "songs"))))
        self.points_box.currentIndexChanged.connect(self._on_points)
        row.addWidget(pair("Points:", self.points_box))
        self.layout_box = QComboBox()
        self.layout_box.addItem("Map (PCA)", "map")
        for name in SONG_LAYOUTS:
            self.layout_box.addItem(LAYOUTS[name].label, name)
        self.layout_box.addItem("Axes", "axes")
        self.layout_box.setToolTip(
            "Map (PCA): the main directions in which the songs differ, for the ticked measures; keeps the large "
            "distances.\nUMAP, densMAP, PaCMAP, t-SNE: each song placed beside its nearest songs (far fewer are "
            "lost than on the PCA map), large distances less faithful; densMAP keeps them best, t-SNE the most "
            "neighbours.\nAxes: two statistics of your choice, in their units.")
        self.layout_box.setCurrentIndex(max(0, self.layout_box.findData(s.value(f"{self.key}/layout", "map"))))
        self.layout_box.currentIndexChanged.connect(self._on_layout)
        row.addWidget(pair("Layout:", self.layout_box))
        self.dims_box = QComboBox()
        self.dims_box.addItem("2D", 2)
        self.dims_box.addItem("3D", 3)
        self.dims_box.addItem("Matrix", 0)
        self.dims_box.setToolTip("2D or 3D map, or the matrix of distances between every two songs (in the "
                                 "perspective), ordered so that similar songs sit together")
        self.dims_box.setCurrentIndex(max(0, self.dims_box.findData(int(s.value(f"{self.key}/dims", 2)))))
        self.dims_box.currentIndexChanged.connect(self._on_layout)
        row.addWidget(self.dims_box)

        self.persp = QToolButton()
        self.persp.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.persp.setToolTip("Which measures decide where songs lie (Map layout) and which songs are nearest")
        menu = _StayOpenMenu(self.persp)
        for name, items in PRESETS.items():
            menu.addAction(name, lambda items=items: self._set_items(set(items)))
        menu.addSeparator()
        self.item_actions = {}
        for item in ITEMS:
            a = menu.addAction(ITEM_LABELS[item])
            a.setCheckable(True)
            a.toggled.connect(lambda on, item=item: self._toggle_item(item, on))
            self.item_actions[item] = a
        menu.aboutToShow.connect(self._sync_item_actions)
        self.persp.setMenu(menu)
        row.addWidget(pair("Perspective:", self.persp))

        self.axis_boxes = []
        keys = _axis_keys()
        for name, default in (("X", "brightness.median"), ("Y", "loudness.median"), ("Z", "onset.median")):
            box = PickerCombo()
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            for k in keys:
                box.add(k, k, _stat_path(k, k))      # labels are filled once the statistics are known
            box.setCurrentIndex(max(0, box.findData(s.value(f"{self.key}/{name.lower()}", default))))
            box.currentIndexChanged.connect(lambda _i: self._redraw(keep_view=False))
            self.axis_boxes.append(box)
            row.addWidget(pair(f"{name}:", box))
        self.x_pair, self.y_pair, self.z_pair = (b.parentWidget() for b in self.axis_boxes)

        def check(text, key, default, tip):
            box = QCheckBox(text)
            box.setChecked(s.value(f"{self.key}/{key}", default, type=bool))
            box.setToolTip(tip)
            box.toggled.connect(lambda on: (QSettings().setValue(f"{self.key}/{key}", on), self._redraw()))
            row.addWidget(box)
            return box

        self.arrows = check("Arrows", "arrows", True, ARROWS_TIP)
        self.ranges = check("Ranges", "ranges", False, "Each song's 10th to 90th percentile of the measures on "
                                                       "the axes: short = steady, long = it travels")
        self.medians = check("Medians", "medians", True, "Lines at the selection's medians")
        self.names = check("Names", "names", False, "Songs' names, as many as fit without overlapping (the "
                                                    "focused song is always named, checked songs first)")
        self.names.toggled.disconnect()
        self.names.toggled.connect(lambda on: (QSettings().setValue(f"{self.key}/names", on), self._draw_names()))
        self.drops = check("Drop lines", "drops", False, "3D: a line from each song down to the floor, so height "
                                                        "and place on the floor read separately")
        self.view_buttons = []
        for text, tip, fn in (("Home", "The whole map from the default direction", lambda: self._home3d()),
                              ("↓X", "Look down the X axis", lambda: self._look(0)),
                              ("↓Y", "Look down the Y axis", lambda: self._look(1)),
                              ("↓Z", "Look down the Z axis: the 2D view of X and Y", lambda: self._look(2))):
            b = QToolButton(text=text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
            self.view_buttons.append(b)

        self.group_box = QComboBox()
        self.group_box.addItem("None", "")
        for key, label in {**GROUPINGS, **SECTION_GROUPS}.items():
            self.group_box.addItem(label, key)
        self.group_box.setToolTip("Groups of songs: coloured alike, listed beside the map, outlined when ticked "
                                  "(Song and Part letter: sections only)")
        self.group_box.setCurrentIndex(max(0, self.group_box.findData(s.value(f"{self.key}/group", "album"))))
        self.group_box.currentIndexChanged.connect(self._on_grouping)
        row.addWidget(pair("Groups:", self.group_box))
        self.color_box = PickerCombo()
        self.color_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.color_box.add("Group", "group")
        self.color_box.add("Plain", "plain")
        for k in keys:
            self.color_box.add(k, k, _stat_path(k, k))
        self.color_box.setCurrentIndex(max(0, self.color_box.findData(s.value(f"{self.key}/colour", "group"))))
        self.color_box.currentIndexChanged.connect(self._on_color_mode)
        row.addWidget(pair("Colour:", self.color_box))
        self.size_box = QSpinBox()
        self.size_box.setRange(1, 16)
        self.size_box.setSpecialValueText("Auto")       # the minimum, 1, stands for Auto
        self.size_box.setSuffix(" px")
        self.size_box.setValue(1)
        remember(self.size_box, f"{self.key}/size")
        self.size_box.valueChanged.connect(lambda _v: self._resize_points())
        row.addWidget(pair("Size:", self.size_box))
        self._auto_size = self._drawn_size = POINT_SIZES[1]
        self._size_timer = QTimer(self, singleShot=True, interval=120)
        self._size_timer.timeout.connect(self._resize_points)

        # --- plot ---
        self.view = _PickViewBox()
        self.view.sigPicked.connect(self._on_picked)
        self.plot = pg.PlotWidget(background="#121216", viewBox=self.view,
                                  axisItems={"bottom": _ValueAxis("bottom"), "left": _ValueAxis("left")})
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        frame(self.plot)
        p = self.plot.getPlotItem()
        self.scatter = pg.ScatterPlotItem(size=8, hoverable=True, tip=None, pen=None)
        self.scatter.sigHovered.connect(self._on_hover)
        self.scatter.sigClicked.connect(self._on_click)
        self.plot.getViewBox().sigRangeChanged.connect(self._place_arrow_labels)
        self.plot.getViewBox().sigResized.connect(self._place_arrow_labels)
        self.plot.getViewBox().sigRangeChanged.connect(lambda *_a: self._size_timer.start())
        self.plot.getViewBox().sigResized.connect(lambda *_a: self._size_timer.start())
        self.ring = pg.ScatterPlotItem(size=17, symbol="o", brush=None, pen=pg.mkPen("#ffffff", width=2))
        self.playing = pg.ScatterPlotItem(size=13, symbol="t1", brush=None, pen=pg.mkPen("#ffd75e", width=2))
        self.whiskers = pg.ErrorBarItem(beam=0, pen=pg.mkPen(255, 255, 255, 40))
        self.arrow_lines = pg.PlotCurveItem(pen=pg.mkPen("#e0b060", width=1.3), connect="pairs")
        self.arrow_heads = pg.ScatterPlotItem(size=5, brush=pg.mkBrush("#e0b060"), pen=None)
        self.median_lines = [pg.InfiniteLine(angle=a, pen=pg.mkPen("#666670", style=Qt.PenStyle.DashLine))
                             for a in (90, 0)]
        self.name_layer = _NameLayer()
        for item in (self.whiskers, *self.median_lines, self.arrow_lines, self.arrow_heads, self.scatter, self.ring,
                     self.playing):
            p.addItem(item)
        p.addItem(self.name_layer, ignoreBounds=True)
        self.hulls: list = []                  # outline items and their labels
        self.groups: dict[str, list[int]] = {}
        self.group_colors: dict[str, QColor] = {}
        self.outlined: set[str] = set()        # ticked groups: the user's and the focused song's
        self._by_focus: set[str] = set()       # … those ticked for the focused song (not saved)
        self._focus_synced = (None, -1)        # (ids, row) the focus ticks were last set for
        self.arrow_labels: list[pg.TextItem] = []
        self._small = QFont()
        self._small.setPointSizeF(8)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: gray;")

        self.bar = ColorBar()                   # the songs' colours (a measure), also the matrix strip's
        self.bar.hide()
        self.matrix_bar = ColorBar()            # the matrix's distances
        self.matrix_bar.hide()

        # --- legend: the groups, ticked = outlined ---
        self.legend = QListWidget()
        self.legend.setToolTip("Tick a group to outline it (the focused song's groups always are).\n"
                               "Double-click a group, or its outline, to show its songs.")
        self.legend.itemChanged.connect(self._on_legend_tick)
        self.legend.itemDoubleClicked.connect(lambda item: self._show_group(item.data(Qt.ItemDataRole.UserRole)))
        all_btn, none_btn = QPushButton("All"), QPushButton("None")
        all_btn.clicked.connect(lambda: self._outline_all(True))
        none_btn.clicked.connect(lambda: self._outline_all(False))
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Outline:"))
        buttons.addWidget(all_btn)
        buttons.addWidget(none_btn)
        self.fill = QSpinBox()
        self.fill.setRange(0, 100)
        self.fill.setSingleStep(5)
        self.fill.setSuffix(" %")
        self.fill.setPrefix("Fill ")
        self.fill.setToolTip("Opacity of the outlines' fill (0 %: edges only)")
        self.fill.setValue(int(QSettings().value(f"{self.key}/fill", 15)))
        self.fill.valueChanged.connect(lambda v: (QSettings().setValue(f"{self.key}/fill", v),
                                                  self._outlines_changed()))
        buttons.addWidget(self.fill)
        self.legend_box = QWidget()
        side = QVBoxLayout(self.legend_box)
        side.setContentsMargins(0, 0, 0, 0)
        side.addLayout(buttons)
        side.addWidget(self.legend, 1)

        # --- nearest songs to the focused one, in the full perspective ---
        self.near_title = QLabel()
        self.near_title.setWordWrap(True)
        self.near = QTreeWidget()
        self.near.setHeaderLabels(["Song", "Distance"])
        self.near.setRootIsDecorated(False)
        self.near.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.near.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.near.header().setStretchLastSection(False)
        self.near.setToolTip("Songs nearest the focused one in the perspective's full vectors (not only the axes "
                             "shown). Double-click to play.")
        self.near.itemDoubleClicked.connect(lambda item: self._play_row(item.data(0, Qt.ItemDataRole.UserRole + 1)))
        play, decks = QPushButton("Play"), QPushButton("Send to decks")
        play.clicked.connect(self._play_nearest)
        decks.setToolTip(f"The focused song and its {MAX_DECKS - 1} nearest on the Audition decks")
        decks.clicked.connect(self._nearest_to_decks)
        near_buttons = QHBoxLayout()
        near_buttons.addWidget(play)
        near_buttons.addWidget(decks)
        near_box = QWidget()
        near_col = QVBoxLayout(near_box)
        near_col.setContentsMargins(0, 0, 0, 0)
        near_col.addWidget(self.near_title)
        near_col.addWidget(self.near, 1)
        near_col.addLayout(near_buttons)
        self.side = QSplitter(Qt.Orientation.Vertical)
        self.side.addWidget(self.legend_box)
        self.side.addWidget(near_box)
        self.side.setMinimumWidth(160)
        remember(self.side, f"{self.key}/side")

        self.stack = QStackedWidget()
        self.stack.addWidget(self.plot)
        self.matrix = pg.PlotWidget(background="#121216")
        self.matrix.setMenuEnabled(False)
        self.matrix.hideButtons()
        self.matrix.setAspectLocked(True)
        self.matrix.invertY(True)
        frame(self.matrix)
        self.matrix.getAxis("bottom").setStyle(showValues=False)
        self.matrix_image = pg.ImageItem()
        self.matrix_strip = pg.ImageItem()       # group colours of the rows, left of the matrix
        self.matrix.addItem(self.matrix_image)
        self.matrix.addItem(self.matrix_strip)
        self.matrix.scene().sigMouseMoved.connect(self._on_matrix_hover)
        self.matrix.scene().sigMouseClicked.connect(self._on_matrix_click)
        self._matrix: tuple | None = None        # (x it was computed from, distances, order)
        self.stack.addWidget(self.matrix)
        self.waiting = QLabel()               # an empty map while a layout of new points is placed
        self.waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.waiting.setWordWrap(True)
        self.waiting.setStyleSheet("background: #121216; color: gray;")
        self.stack.addWidget(self.waiting)
        self._drawn = None                    # (what, dims, mode, ids) of the picture on screen
        self.scene3d = None                   # created the first time 3D is shown
        self.xyz = np.zeros((0, 3))
        left = QWidget()
        left_col = QVBoxLayout(left)
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.addWidget(self.stack, 1)
        left_col.addWidget(self.matrix_bar)
        left_col.addWidget(self.bar)
        # The map and the side column (groups, nearest songs), the divider dragged to share the width.
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(left)
        self.split.addWidget(self.side)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setCollapsible(0, False)
        self.split.setSizes([800, SIDE_WIDTH])
        remember(self.split, f"{self.key}/split")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(row)
        layout.addWidget(self.split, 1)
        layout.addWidget(self.status)

        state.selectionChanged.connect(self._on_selection)
        state.embeddingChanged.connect(self._on_embedding)
        state.libraryChanged.connect(self._on_selection)     # tags (groups) and summaries may have changed
        state.shownChanged.connect(self._restyle)
        state.focusChanged.connect(self._on_focus)
        state.currentTrackChanged.connect(self._draw_marks)
        state.positionChanged.connect(self._on_position)
        self._update_persp_text()
        self._show_controls()

    # --- data ---------------------------------------------------------------------------

    def _on_selection(self, *_args) -> None:
        """Another selection, or a changed library: summaries and groups are taken again."""
        self.profiles = None
        self._invalidate()

    def _on_embedding(self, _emb) -> None:
        self._invalidate()

    def _invalidate(self) -> None:
        self._dirty = True
        if self.isVisible():
            self._refresh()

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        if self._dirty:
            self._refresh()

    def _refresh(self) -> None:
        """Make sure the summaries are those of the current selection, then place the songs."""
        project, sel = self.state.project, self.state.sel
        ids = project.selection_ids(sel)
        if self.profiles is not None and self.profiles.track_ids.tolist() == ids:
            self._dirty = False
            self._compute()
            return
        stale = project.profile_store.stale(ids)
        if len(stale) <= MAX_DIRECT:
            self._set_profiles(project.song_profiles(sel), sel)
        elif not self._loading:
            self._loading = True
            self.status.setText(f"Summarising {len(stale)} songs…")

            def job(project, progress, sel=sel):
                return sel, project.song_profiles(sel, progress)

            self.jobs.submit("Summarising songs", job, lambda r: self._job_done(*r))

    def _job_done(self, sel: int, profiles: Profiles) -> None:
        self._loading = False
        if sel == self.state.sel:
            self._set_profiles(profiles, sel)
        else:
            self._invalidate()

    def _set_profiles(self, profiles: Profiles, _sel: int) -> None:
        self.profiles = profiles
        self.ids = profiles.track_ids
        self._dirty = False
        for box in (*self.axis_boxes, self.color_box):
            for i in range(box.count()):
                key = box.itemData(i)
                if key and key not in ("group", "plain"):
                    text = self._stat_label(key)
                    box.setItemText(i, text)
                    path = _stat_path(key, text)
                    box.setItemData(i, path, PATH)
                    box.setItemData(i, _stat_short(key, text), LABEL)
        self._regroup()
        self._compute(keep_view=False)

    def _stat_label(self, key: str) -> str:
        if key == "year":
            return "Year"
        if key in FORM_KEYS:
            return f"{FORM_LABELS[key[5:]]} (current space)"
        if key in SONGSTAT_KEYS:
            return f"{SONG_STATS[key[9:]].label} (song statistic)"
        return self.profiles.stat(key).label if self.profiles is not None else key

    def _values(self, key: str) -> np.ndarray:
        if key == "year":
            tracks = self.state.project.tracks()
            return np.array([tracks[int(t)].year or np.nan for t in self.ids], dtype=float)
        if key in FORM_KEYS:
            emb = self.state.embedding
            return form_values(emb, self.ids, key[5:]).astype(float) if emb is not None else \
                np.full(len(self.ids), np.nan)
        if key in SONGSTAT_KEYS:
            m = self._songstats([key[9:]])
            return m[:, 0] if m is not None else np.full(len(self.ids), np.nan)
        v = self.profiles.column(key).astype(float)
        if self._sections is not None:          # each section takes its song's value
            return np.where(self._song_rows >= 0, v[np.maximum(self._song_rows, 0)], np.nan)
        return v

    def _fmt(self, key: str):
        if key == "year":
            return lambda v: f"{v:.0f}" if np.isfinite(v) else "–"
        if key in FORM_KEYS:
            digits = 2 if key == "form.repetition" else 1
            return lambda v: f"{v:.{digits}f}" if np.isfinite(v) else "–"
        if key in SONGSTAT_KEYS:
            return SONG_STATS[key[9:]].fmt
        return self.profiles.stat(key).fmt

    def _form(self) -> np.ndarray | None:
        """(songs × 3) the form measures in the current space, in `self.ids` order; None without them
        (a space whose song forms are still being added)."""
        emb = self.state.embedding
        if emb is None or emb.form is None:
            return None
        return np.column_stack([form_values(emb, self.ids, k) for k in FORM_MEASURES])

    def _songstats(self, keys=SONG_STAT_KEYS) -> np.ndarray | None:
        """(songs × keys) the song statistics (`analysis.song_stats`) of the current space in `self.ids`
        order (NaN for a song it lacks); None without a space. Computed once per space, shared with the
        Statistics panel (`AppState.song_stats_soon`; in a background job for a large space, None
        meanwhile)."""
        emb = self.state.embedding
        if emb is None:
            return None
        stats = self.state.song_stats_soon(emb, self.jobs, self._song_stats_ready, self.profiles)
        if stats is None:                       # computed in a job: drawn again when ready
            self.status.setText(f"Computing the statistics of {len(emb.track_ids)} songs…")
            return None
        rows = np.array([stats.row(int(t)) for t in self.ids], dtype=int)
        cols = [SONG_STAT_KEYS.index(k) for k in keys]
        out = stats.values[np.maximum(rows, 0)][:, cols].astype(float)
        out[rows < 0] = np.nan
        return out

    def _song_stats_ready(self, _stats) -> None:
        if self.isVisible():
            self._compute()
        else:
            self._dirty = True

    def _histograms(self) -> np.ndarray | None:
        emb = self.state.embedding
        if emb is None or emb.states is None:
            return None
        return histograms_for(state_histograms(emb), emb.track_ids, self.ids)

    def _compute(self, keep_view: bool = True) -> None:
        """Perspective vectors and the map (Map layout), then draw."""
        if self.profiles is None:
            return
        if self._points() != "songs":
            self._compute_sections(keep_view)
            return
        if self._sections is not None or self.ids is not self.profiles.track_ids:
            self._sections, self.ids = None, self.profiles.track_ids
            self._regroup()
        self._x, columns = perspective_matrix(self.profiles, self.items, self._histograms(), self._form(),
                                              self._songstats() if "songstats" in self.items else None)
        self._pca_map = song_map(self._x, self.ids, columns)
        self._place(keep_view=keep_view)

    # --- sections as points ----------------------------------------------------------------

    def _points(self) -> str:
        return self.points_box.currentData()

    def _on_points(self, *_args) -> None:
        QSettings().setValue(f"{self.key}/points", self._points())
        self._focused_row = self._playing = -1
        self._show_controls()                # not _on_layout: it would place the old points again first
        self._compute(keep_view=False)

    def _what(self) -> str:
        return "songs" if self._sections is None else "sections"

    def _compute_sections(self, keep_view: bool) -> None:
        """Every section of the selection's songs as a point: the mean of its beats in the current space
        (or that minus its song's mean), centred; the map is their PCA, the axes named after the
        space's components."""
        emb = self.state.embedding
        if emb is None or emb.parts is None:
            self._sections, self.ids, self._song_rows = None, np.zeros(0, np.int64), np.zeros(0, np.int64)
            self._x = np.zeros((0, 0))
            self._pca_map = song_map(self._x, self.ids, [])
            self._regroup()
            self._place(keep_view=keep_view)
            self.status.setText("The current space has no song forms yet: they are being added in the background")
            return
        sec = song_sections(emb, track_ids=self.profiles.track_ids)
        x = sec.points(role=self._points() == "roles").astype(np.float64)
        x = x - x.mean(axis=0) if len(x) else x
        columns = []
        for k in range(x.shape[1]):
            name = emb.component_label(k)
            columns.append(Column(f"pc.{k}", f"PC{k + 1}: {name}", "pc", f"more {name}", f"less {name}"))
        row_of = {int(t): i for i, t in enumerate(self.profiles.track_ids)}
        self._sections, self.ids = sec, sec.track_ids
        self._song_rows = np.array([row_of.get(int(t), -1) for t in sec.track_ids], np.int64)
        self._x = x
        self._pca_map = song_map(x, self.ids, columns)
        self._focused_row = self._focused_row if 0 <= self._focused_row < len(self.ids) else -1
        self._regroup()
        self._place(keep_view=keep_view)

    # --- placing: the PCA map or a neighbour layout --------------------------------------------

    def _method(self) -> str:
        """"pca" or a neighbour layout's name (the Axes layout and sections asked for Axes: "pca")."""
        chosen = self.layout_box.currentData()
        return chosen if chosen in SONG_LAYOUTS else "pca"

    @staticmethod
    def _layout(x: np.ndarray, method: str, dims: int, reference: np.ndarray) -> tuple[np.ndarray, dict]:
        """(coords (n, dims), quality): no Qt, so it can run in a job."""
        coords = layout_points(x, method, dims, reference=reference)
        return coords, map_quality(x, coords[:, :dims])

    def _place(self, keep_view: bool = True) -> None:
        """The map to show: the PCA map, or the chosen neighbour layout (cached; computed at once, or in a
        background job for many points), and its measures; then draw. While a job places the points, the
        last picture stays if it showed the same points (`_waiting`), else the map is empty."""
        pca, x, dims = self._pca_map, self._x, self._dims()
        shown = self.map, self.quality
        self.map, self.quality, self._want, self._note = pca, None, None, ""
        if pca is None or x is None:
            return
        if dims and self._mode() != "axes" and x.shape[1] and len(x) > 2:
            method = self._method()
            if method != "pca" and len(x) < MIN_POINTS:
                self._note = f"too few {self._what()} for {LAYOUTS[method].label}: the PCA map is shown"
                method = "pca"
            digest = hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).hexdigest()
            key = (method, dims, x.shape, digest)
            self._want = key
            hit = self._layouts.get(key)
            compiling = method in ("umap", "densmap") and not MapPanel._umap_ready
            limit = PCA_BACKGROUND if method == "pca" else BACKGROUND_POINTS
            if hit is None and len(x) <= limit and not compiling:
                hit = self._layout(x, method, dims, pca.coords)
                self._keep(key, hit)
            elif hit is None:
                self._submit_layout(key, x, method, dims, pca.coords)
            else:
                self._layouts.move_to_end(key)
            if hit is not None:
                coords, self.quality = hit
                if method != "pca":
                    self.map = placed_map(x, self.ids, pca.columns, coords, title=LAYOUTS[method].label)
            elif method != "pca":
                self._waiting(shown, LAYOUTS[method].label)
                return
        self._redraw(keep_view=keep_view)

    def _waiting(self, shown: tuple, label: str) -> None:
        """A neighbour layout is being placed in the background. The same points as last drawn, in the
        same view (a new perspective, layout or space): keep that picture until the layout arrives. Other
        points (songs ↔ sections, another selection) or another view: an empty map saying so. Either way
        the panel stays consistent with the points (`self.map` is the old map of the same points, or the
        PCA map of the new ones, not drawn)."""
        text = f"Placing {len(self.ids)} {self._what()} by {label} in the background…"
        last = self._drawn
        same = (last is not None and shown[0] is not None and last[:3] == (self._what(), self._dims(), "map")
                and np.array_equal(last[3], self.ids))
        if same:
            self.map, self.quality = shown
            self.status.setText(f"{text} The map shows the last picture until then.")
        else:
            self._drawn = None
            self.waiting.setText(text)
            self.stack.setCurrentWidget(self.waiting)
            self.status.setText(text)

    def _keep(self, key, value) -> None:
        self._layouts[key] = value
        while len(self._layouts) > CACHE:
            self._layouts.popitem(last=False)

    def _placing(self) -> str:
        """The layout being computed for the map asked for ("" if none)."""
        key = self._want
        if key is None or key not in self._pending:
            return ""
        return LAYOUTS[key[0]].label if key[0] in LAYOUTS else "PCA"

    def _submit_layout(self, key, x: np.ndarray, method: str, dims: int, reference: np.ndarray) -> None:
        if key in self._pending and self.jobs.busy:
            return                                      # already on its way
        self._pending.add(key)
        label = LAYOUTS[method].label if method in LAYOUTS else "the PCA map's measures"
        title = f"Placing {len(x)} {self._what()} ({label})"
        x, reference = x.copy(), np.array(reference, copy=True)

        def job(_project, progress, x=x, method=method, dims=dims, reference=reference):
            report(progress, title, 0, 0)
            return self._layout(x, method, dims, reference)

        self.jobs.submit(title, job, lambda result, key=key: self._layout_done(key, result))

    def _layout_done(self, key, result) -> None:
        if key[0] in ("umap", "densmap"):
            MapPanel._umap_ready = True
        self._pending.discard(key)
        self._keep(key, result)
        if key == self._want:
            self._place(keep_view=key[0] == "pca")

    def _section_span(self, r: int) -> tuple[float, float]:
        """(start, end) in seconds of section r in its song."""
        emb, sec = self.state.embedding, self._sections
        a, b = int(sec.starts[r]), int(sec.ends[r])
        return float(emb.times[a]), float(emb.times[b - 1] + emb.durations[b - 1])

    def _point_name(self, r: int) -> str:
        tid = int(self.ids[r])
        if self._sections is None:
            return self._short(tid)
        return f"{self._short(tid)} [{self._sections.part_name(r)}]"

    def _point_cue(self, r: int) -> float:
        """Where a point's song starts on a deck: a section's start, a song's typical moment."""
        from ..audition import typical_moment

        tid = int(self.ids[r])
        if self._sections is not None:
            return self._section_span(r)[0]
        emb = self.state.embedding
        return typical_moment(emb, tid) if emb is not None and tid in emb else 0.0

    def _play_row(self, r) -> None:
        if r is None or not 0 <= int(r) < len(self.ids):
            return
        r = int(r)
        self.state.request_seek(int(self.ids[r]), self._section_span(r)[0] if self._sections is not None else 0.0)

    def _focus_row(self, r: int) -> None:
        """Focus point r; clicked again, it is un-picked (no song focused)."""
        tid = int(self.ids[r])
        if tid == self.state.focus and self._row(tid) == r:
            self._focused_row = -1
            self.state.set_focus(-1)
            return
        self._focused_row = r
        if tid == self.state.focus:
            self._on_focus()               # another section of the focused song
        else:
            self.state.set_focus(tid)

    def _rows_to_decks(self, rows: list[int], replace: bool = True) -> None:
        from ..audition import DeckSpec

        self.state.send_to_decks([DeckSpec(int(self.ids[r]), self._point_cue(r)) for r in rows[:MAX_DECKS]],
                                 replace=replace)

    def _playing_row(self) -> int:
        """The point of the playing song: in sections, the section playing now."""
        tid = self.state.current_track
        if self._sections is None:
            return self._row(tid)
        rows = np.flatnonzero(self.ids == int(tid))
        for r in rows:
            a, b = self._section_span(int(r))
            if a <= self.state.position < b:
                return int(r)
        return -1

    def _on_position(self, _seconds: float) -> None:
        if self._sections is not None and self.isVisible() and self._playing_row() != self._playing:
            self._draw_marks()

    # --- perspective ----------------------------------------------------------------------

    def _sync_item_actions(self) -> None:
        has_states = self.state.embedding is not None and self.state.embedding.states is not None
        has_form = self.state.embedding is not None and self.state.embedding.form is not None
        for item, a in self.item_actions.items():
            a.blockSignals(True)
            a.setChecked(item in self.items)
            a.blockSignals(False)
            if item == "states":
                a.setEnabled(has_states)
                a.setToolTip("" if has_states else "The current space has no sound states")
            elif item == "songstats":
                a.setEnabled(self.state.embedding is not None)
                a.setToolTip("The Statistics panel's 36 numbers per song (key, sections, recurrence, tempo, sound, "
                             "harmony, tune, parts, duration) in the current space, each standardised; a song without some of them, "
                             "for want of a clear key or of its parts, sits at their middle")
            elif item == "form":
                a.setEnabled(has_form)
                a.setToolTip("How each song is built in the current space: "
                             + "; ".join(f"{FORM_LABELS[k].lower()}: {FORM_TIPS[k][0].lower()}{FORM_TIPS[k][1:]}"
                                         for k in FORM_MEASURES) if has_form else
                             "The current space has no song forms yet (they are being added)")

    def _set_items(self, items: set[str]) -> None:
        self.items = items
        QSettings().setValue(f"{self.key}/items", sorted(items))
        self._sync_item_actions()
        self._update_persp_text()
        self._compute(keep_view=False)

    def _toggle_item(self, item: str, on: bool) -> None:
        self._set_items(self.items | {item} if on else self.items - {item})

    def _update_persp_text(self) -> None:
        name = next((n for n, items in PRESETS.items() if set(items) == self.items), None)
        self.persp.setText(name or (f"{len(self.items)} measures" if self.items else "Nothing ticked"))

    # --- drawing ----------------------------------------------------------------------------

    def _mode(self) -> str:
        """"map" (the PCA map or a neighbour layout) or "axes" (sections: never; their songs' statistics would
        stack them)."""
        return "axes" if self._points() == "songs" and self.layout_box.currentData() == "axes" else "map"

    def _dims(self) -> int:
        """2, 3, or 0 for the distance matrix."""
        return int(self.dims_box.currentData())

    def show_axes(self, x: str, y: str) -> None:
        """Songs placed by two statistics (axis keys) on the 2D Axes layout (Statistics: Show in the Map)."""
        for box, value in ((self.points_box, "songs"), (self.layout_box, "axes"), (self.dims_box, 2)):
            box.blockSignals(True)
            box.setCurrentIndex(max(0, box.findData(value)))
            box.blockSignals(False)
        for box, key in zip(self.axis_boxes, (x, y)):
            box.blockSignals(True)
            box.setCurrentIndex(max(0, box.findData(key)))
            box.blockSignals(False)
        QSettings().setValue(f"{self.key}/layout", "axes")
        QSettings().setValue(f"{self.key}/dims", 2)
        if self._sections is not None:                 # sections were the points: songs again
            self._on_points()
        else:
            self._on_layout()

    def _on_layout(self, *_args) -> None:
        QSettings().setValue(f"{self.key}/layout", self.layout_box.currentData())
        QSettings().setValue(f"{self.key}/dims", self._dims())
        self._show_controls()
        self._place(keep_view=False)

    def _show_controls(self) -> None:
        """The controls, plot or scene that suit the layout, the dimensions and the points."""
        matrix = self._dims() == 0
        axes = self._mode() == "axes" and not matrix
        three = self._dims() == 3
        for w in (self.x_pair, self.y_pair, self.ranges, self.medians):
            w.setVisible(axes)
        self.z_pair.setVisible(axes and three)
        for w in (self.drops, *self.view_buttons):
            w.setVisible(three)
        self.arrows.setVisible(not axes and not matrix)
        self.names.setVisible(not matrix)          # the matrix names its rows when they are tall enough
        sections = self._points() != "songs"
        self.layout_box.parentWidget().setVisible(not matrix)
        axes_item = self.layout_box.model().item(self.layout_box.findData("axes"))
        axes_item.setEnabled(not sections)
        axes_item.setToolTip("Not for sections: their songs' statistics would stack a song's sections on one "
                             "point" if sections else "")
        self.persp.parentWidget().setVisible(not sections)      # sections: placed in the current space
        if not matrix:
            self.matrix_bar.hide()
        if three and self.scene3d is None:
            self._make_scene3d()
        self.stack.setCurrentWidget(self._view_widget())
        self.persp.parentWidget().setToolTip("" if not axes else
                                             "In the Axes layout the perspective decides the nearest songs only")

    def _view_widget(self) -> QWidget:
        dims = self._dims()
        return self.matrix if dims == 0 else self.scene3d if dims == 3 and self.scene3d is not None else self.plot

    def _redraw(self, *_args, keep_view: bool = True) -> None:
        if self.profiles is None or self.map is None:
            return
        if self.stack.currentWidget() is self.waiting:
            if self._placing() not in ("", "PCA"):
                return                        # the map stays empty until the layout arrives
            self.stack.setCurrentWidget(self._view_widget())
            keep_view = False
        self._drawn = (self._what(), self._dims(), self._mode(), self.ids)
        for key, box in zip(("x", "y", "z"), self.axis_boxes):
            QSettings().setValue(f"{self.key}/{key}", box.currentData())
        bottom, left = self.plot.getAxis("bottom"), self.plot.getAxis("left")
        self._clear_texts(self.arrow_labels)
        tips = np.zeros((0, 2))
        if self._mode() == "axes":
            kx, ky = (box.currentData() for box in self.axis_boxes[:2])
            self.pos = np.column_stack([self._values(kx), self._values(ky)])
            bottom.fmt, left.fmt = self._fmt(kx), self._fmt(ky)
            bottom.setLabel(self._stat_label(kx))
            left.setLabel(self._stat_label(ky))
            self.arrow_lines.setData([], [])
            self.arrow_heads.setData(x=[], y=[])
            self._draw_ranges(kx, ky)
            self._draw_medians()
            ok = np.isfinite(self.pos).all(axis=1)
            text = f"{ok.sum()} songs"
            if ok.sum() > 2:
                r = np.corrcoef(self.pos[ok, 0], self.pos[ok, 1])[0, 1]
                text += f" · correlation of x and y: r = {r:+.2f}"
            if (~ok).any():
                text += f" · {(~ok).sum()} without a value not shown"
            self.status.setText(text)
        else:
            m = self.map
            self.pos = m.coords[:, :2].copy()
            bottom.fmt = left.fmt = None
            bottom.setLabel(m.axis_name(0) if self._x.shape[1] else "")
            left.setLabel(m.axis_name(1) if self._x.shape[1] else "")
            self._clear_ranges()
            for line in self.median_lines:
                line.hide()
            if self.arrows.isChecked() and self._x.shape[1]:
                tips = self._draw_arrows()
            else:
                self.arrow_lines.setData([], [])
                self.arrow_heads.setData(x=[], y=[])
            self.arrows.setToolTip(ARROWS_TIP if not m.title else
                                   ARROWS_TIP + ".\nOn a neighbour layout the arrows are the statistics' correlations "
                                   "with its coordinates: a linear summary of a map that is not linear.")
            faithful = self._faithful_text()
            if self._sections is not None:
                shown = m.coverage[2] if self._dims() == 3 else m.coverage[1]
                songs = len(set(self.ids.tolist()))
                by = ("how they sound beside the rest of their song" if self._points() == "roles"
                      else "how they sound")
                how = f"by {m.title}" if m.title else f"this map shows {100 * shown:.0f} % of how they differ"
                self.status.setText(f"{len(self.ids)} sections of {songs} songs (labelled parts of at least 8 audible "
                                    f"beats in the space '{self.state.embedding.name}'), placed by {by}; {how}"
                                    f"{faithful}.")
            elif not self._x.shape[1]:
                self.status.setText("Tick some measures in Perspective")
            elif m.title:
                self.status.setText(f"{m.title} map of these {len(self.ids)} songs: each lies near the songs nearest "
                                    f"to it, and its axes have no meaning of their own{faithful}. Nearby songs sound "
                                    f"alike in: {self._items_text()}.")
            else:
                shown, other = (m.coverage[2], m.coverage[1]) if self._dims() == 3 else (m.coverage[1], m.coverage[2])
                self.status.setText(f"This map shows {100 * shown:.0f} % of how these {len(self.ids)} songs differ "
                                    f"({100 * other:.0f} % with {'two' if self._dims() == 3 else 'three'} axes)"
                                    f"{faithful}. Nearby songs sound alike in: {self._items_text()}.")
        if self._dims() == 3 and self.scene3d is not None:
            self._compute_xyz()
            self._build3d()
        self._restyle()             # colours, outlines, names (2D, 3D or the matrix)
        self._draw_marks()
        self._update_nearest()
        self._fit(tips, keep_view)
        self._place_arrow_labels()
        if self._dims() == 3 and self.scene3d is not None and not keep_view:
            self._home3d()
        QTimer.singleShot(0, self._place_arrow_labels)     # again once the view has its final geometry

    def _faithful_text(self) -> str:
        """' · neighbours kept 45 % · distances ρ 0.71, far 0.49', or why the PCA map is shown."""
        parts = [self._note] if self._note else []
        if self.quality is not None:
            parts.append(describe_quality(self.quality))
        return "".join(f" · {p}" for p in parts if p)

    def _items_text(self) -> str:
        return ", ".join(ITEM_LABELS[i].lower() for i in ITEMS if i in self.items)

    def _clear_ranges(self) -> None:
        self.whiskers.setData(x=None, y=None, left=None, right=None, top=None, bottom=None)

    def _draw_ranges(self, kx: str, ky: str) -> None:
        self._clear_ranges()
        if not self.ranges.isChecked():
            return
        x, y = self.pos[:, 0], self.pos[:, 1]
        args = dict.fromkeys(("left", "right", "top", "bottom"))
        for key, (lo_name, hi_name), v in ((kx, ("left", "right"), x), (ky, ("bottom", "top"), y)):
            measure = key.split(".")[0]
            if measure in SCALARS:
                lo, hi = self._values(f"{measure}.p10"), self._values(f"{measure}.p90")
                args[lo_name], args[hi_name] = np.maximum(v - lo, 0), np.maximum(hi - v, 0)
        ok = np.isfinite(self.pos).all(axis=1)
        self.whiskers.setData(x=x[ok], y=y[ok], **{k: None if a is None else a[ok] for k, a in args.items()})

    def _draw_medians(self) -> None:
        for line, v in zip(self.median_lines, self.pos.T):
            ok = np.isfinite(v)
            line.setVisible(bool(self.medians.isChecked() and ok.any()))
            if ok.any():
                line.setValue(float(np.median(v[ok])))

    def _draw_arrows(self) -> np.ndarray:
        m = self.map
        arrows = [(j, label) for j, label in m.arrows(10, dims=2) if np.hypot(*m.corr[j, :2]) > 0.3]
        reach = np.abs(self.pos).max(axis=0) if len(self.pos) else np.ones(2)
        tips = np.array([m.corr[j, :2] for j, _ in arrows]).reshape(-1, 2) * 0.85 * reach
        pts = np.zeros((2 * len(arrows), 2))
        pts[1::2] = tips
        self.arrow_lines.setData(pts[:, 0], pts[:, 1])
        self.arrow_heads.setData(x=tips[:, 0], y=tips[:, 1])
        for (_j, text), (tx, ty) in zip(arrows, tips):
            label = pg.TextItem(text, color="#e0b060")
            label.setFont(self._small)
            label.setPos(tx, ty)
            self.plot.addItem(label)
            self.arrow_labels.append(label)
        return tips * 1.35          # room for the labels beyond the tips

    def _place_arrow_labels(self, *_args) -> None:
        """Each arrow label beside its tip, moved by whole lines (0, +1, −1, +2…) until it overlaps
        no label placed before it (longest arrows first, so they stay closest)."""
        vb = self.plot.getViewBox()
        placed: list[QRectF] = []
        # A placement deferred to the next event loop pass may come after Qt has deleted the labels.
        self.arrow_labels[:] = [label for label in self.arrow_labels if isValid(label)]
        for label in self.arrow_labels:
            pos = label.pos()
            tip = vb.mapViewToScene(pos)
            rect = label.textItem.boundingRect()
            w, h = rect.width(), rect.height()
            right, up = pos.x() >= 0, pos.y() >= 0
            x = tip.x() if right else tip.x() - w
            for k in (0, 1, -1, 2, -2, 3, -3, 4):     # positive k: away from the centre
                a = 1.0 + k if up else -float(k)      # anchor: the label's top is at tip − a·height
                box = QRectF(x, tip.y() - a * h, w, h).adjusted(1, 4, -1, -4)
                if not any(box.intersects(r) for r in placed):
                    break
            placed.append(box)
            label.setAnchor((0.0 if right else 1.0, a))

    def _clear_texts(self, texts: list) -> None:
        for t in texts:
            if isValid(t):
                self.plot.removeItem(t)
        texts.clear()

    # --- point size --------------------------------------------------------------------------

    def _auto(self) -> bool:
        return self.size_box.value() == self.size_box.minimum()

    def _point_size(self, pixels: np.ndarray | None) -> float:
        """The chosen size, or the automatic one from the points' places on screen (`auto_point_size`)."""
        if not self._auto():
            return float(self.size_box.value())
        if pixels is not None:
            self._auto_size = auto_point_size(pixels)
        self.size_box.setToolTip(f"Size of the points. Auto (now {self._auto_size:.0f} px): smaller where they "
                                 f"crowd, larger as you zoom in; checked songs {CHECKED_EXTRA:.0f} px larger")
        return self._auto_size

    def _sizes(self, base: float) -> np.ndarray:
        big = getattr(self, "_big", np.zeros(len(self.ids), bool))
        return np.where(big, base + CHECKED_EXTRA, base)

    def _pixels2d(self) -> np.ndarray | None:
        """Screen pixels of the 2D points inside the view (None before the view has a size)."""
        if not self._auto():
            return None
        vb = self.plot.getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        w, h = vb.width(), vb.height()
        if w < 10 or h < 10 or x1 <= x0 or y1 <= y0:
            return None
        pos = self.pos[np.isfinite(self.pos).all(axis=1)]
        inside = (pos[:, 0] >= x0) & (pos[:, 0] <= x1) & (pos[:, 1] >= y0) & (pos[:, 1] <= y1)
        pos = pos[inside]
        return np.column_stack([(pos[:, 0] - x0) / (x1 - x0) * w, (pos[:, 1] - y0) / (y1 - y0) * h])

    def _pixels3d(self, rows: np.ndarray) -> np.ndarray | None:
        """Screen pixels of the 3D points in front of the camera and inside the canvas."""
        if not self._auto():
            return None
        w, h = self.scene3d.canvas.get_logical_size()
        if w < 10 or h < 10:
            return None
        px = self.scene3d.project(self.xyz[rows])
        ok = np.isfinite(px).all(axis=1) & (px[:, 0] >= 0) & (px[:, 0] <= w) & (px[:, 1] >= 0) & (px[:, 1] <= h)
        return px[ok]

    def _resize_points(self) -> None:
        """Sizes only (a chosen size, or the automatic one after a zoom, pan or resize)."""
        if self.profiles is None or len(self.pos) != len(self.ids) or len(getattr(self, "_big", ())) != len(self.ids):
            return
        if self._dims() == 3:
            pts = getattr(self, "points3d", None)
            if self.scene3d is not None and pts is not None and pts.map_ids is self.ids:
                base = self._point_size(self._pixels3d(pts.map_rows))
                if abs(base - getattr(self, "_drawn_size3d", 0.0)) >= 0.25:
                    self._style3d()
            return
        if self._dims() != 2:
            return
        base = self._point_size(self._pixels2d())
        if abs(base - self._drawn_size) < 0.25:
            return                                        # no visible change
        self._drawn_size = base
        ok = np.isfinite(self.pos).all(axis=1)
        self.scatter.setSize(self._sizes(base)[ok])

    def _restyle(self, *_args) -> None:
        """Colours and sizes of the songs (colour mode, groups, checked songs) and what depends on them:
        outlines, names, the matrix strip, the 3D points."""
        if self.profiles is None or len(self.pos) != len(self.ids):
            return
        ok = np.isfinite(self.pos).all(axis=1)
        shown = set(self.state.shown)
        colors = self._point_colors()
        plain = self.color_box.currentData() == "plain"
        brushes, big, pens = [], [], []
        white = pg.mkPen("#ffffff", width=1.2)
        for row, t in enumerate(self.ids):
            t = int(t)
            c = QColor(colors[row])
            if t in shown:
                brushes.append(pg.mkBrush(self.state.color(t) if plain else c))
                big.append(True)
                pens.append(None if plain else white)
            else:
                if shown:
                    c.setAlpha(70)
                brushes.append(pg.mkBrush(c))
                big.append(False)
                pens.append(None)
        idx = np.flatnonzero(ok)
        self._colors_now = (colors, shown, plain)
        self._big = np.array(big, bool)
        if self._dims() == 2:
            self._drawn_size = self._point_size(self._pixels2d())
            sizes = self._sizes(self._drawn_size)
            self.scatter.setData(x=self.pos[ok, 0], y=self.pos[ok, 1], data=idx, brush=[brushes[i] for i in idx],
                                 size=sizes[idx], pen=[pens[i] for i in idx])
            self._draw_hulls()
        elif self._dims() == 3:
            self._style3d()
            self._hulls3d()
        else:
            self._draw_matrix()
        self._draw_names()

    def _on_focus(self, *_args) -> None:
        """The focused song changed: its ring and name, its groups' outlines, the nearest songs."""
        if self.profiles is None or len(self.pos) != len(self.ids):
            return
        if self._sync_focus_ticks():
            self._show_ticks()
        if self._dims() == 2:
            self._draw_hulls()
        elif self._dims() == 3:
            self._hulls3d()
        self._draw_marks()
        self._draw_names()
        self._update_nearest()

    def _draw_marks(self, *_args) -> None:
        """The ring on the focused song and the triangle on the playing one."""
        if self.profiles is None or len(self.pos) != len(self.ids):
            return
        if self._dims() == 3:
            self._marks3d()
            return
        ok = np.isfinite(self.pos).all(axis=1)
        self._playing = self._playing_row()
        for item, i in ((self.ring, self._row(self.state.focus)), (self.playing, self._playing)):
            if i >= 0 and ok[i]:
                item.setData(x=[self.pos[i, 0]], y=[self.pos[i, 1]])
            else:
                item.setData(x=[], y=[])

    def _name_labels(self, pos: np.ndarray, ok: np.ndarray, size: float) -> list[Label]:
        """Names to show: the focused song's always; with Names ticked, every song's, checked ones first
        (all optional: only those that fit without overlapping are painted)."""
        focus = self._row(self.state.focus)
        rows = np.flatnonzero(ok) if self.names.isChecked() else [r for r in [focus] if r >= 0 and ok[r]]
        shown = set(self.state.shown)
        labels = []
        for r in rows:
            tid = int(self.ids[r])
            focused = r == focus
            p = pos[r]
            labels.append(Label((float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0), self._point_name(r),
                                "#ffffff" if focused else "#c0c0cc" if tid in shown else "#9a9aa8", size,
                                "bottom-left", 3 if focused else 2 if tid in shown else 0, optional=not focused))
        return labels

    def _draw_names(self, *_args) -> None:
        if self.profiles is None or len(self.pos) != len(self.ids):
            return
        if self._dims() == 3:
            self._labels3d()
        else:
            ok = np.isfinite(self.pos).all(axis=1) if self._dims() == 2 else np.zeros(len(self.ids), bool)
            self.name_layer.set_labels(self._name_labels(self.pos, ok, 11.0))

    # --- groups and colours ----------------------------------------------------------------

    def _grouping(self) -> str:
        return self.group_box.currentData() or ""

    def _on_grouping(self, *_args) -> None:
        QSettings().setValue(f"{self.key}/group", self._grouping())
        self._regroup()
        self._restyle()

    def _on_color_mode(self, *_args) -> None:
        QSettings().setValue(f"{self.key}/colour", self.color_box.currentData())
        self._restyle()

    def _regroup(self) -> None:
        """Groups of the current songs, their colours and the legend."""
        by = self._grouping()
        self.groups = {}
        if by in SECTION_GROUPS:                       # sections only: by song, or by part letter
            if self._sections is not None:
                keys = ([self.state.label(int(t)) for t in self.ids] if by == "song"
                        else [f"Part {c}" for c in self._sections.labels])
                for r, k in enumerate(keys):
                    self.groups.setdefault(k, []).append(r)
                self.groups = dict(sorted(self.groups.items(), key=lambda kv: (by == "song" and -len(kv[1]), kv[0])))
        elif by and self.profiles is not None:
            memberships = None
            if by == "selection":
                project = self.state.project
                tracks = list(project.tracks().values())
                memberships = {sel.name: set(project.library.selection_track_ids(sel, tracks))
                               for sel in project.selections() if not sel.builtin}
            self.groups = group_songs(by, self.state.project.tracks(), self.ids, memberships)
        self.group_colors = {}
        n = 0
        for name in self.groups:
            if name == MISSING.get(by):
                self.group_colors[name] = QColor(MISSING_COLOR)
            else:
                self.group_colors[name] = QColor(TRACK_COLORS[n % len(TRACK_COLORS)])
                n += 1
        saved = QSettings().value(f"{self.key}/outlined/{by}") if by else None
        self.outlined = set(str_list(saved)) & set(self.groups)
        self._by_focus, self._focus_synced = set(), (None, -1)
        self._sync_focus_ticks()
        self._fill_legend()

    def _fill_legend(self) -> None:
        self.legend.blockSignals(True)
        self.legend.clear()
        for name, rows in self.groups.items():
            pix = QPixmap(12, 12)
            pix.fill(self.group_colors[name])
            item = QListWidgetItem(QIcon(pix), f"{name} ({len(rows)})")
            item.setData(Qt.ItemDataRole.UserRole, name)
            what = self._what() if len(rows) != 1 else self._what()[:-1]
            item.setToolTip(f"{name}: {len(rows)} {what}\nTick to outline; double-click to show its songs")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            self.legend.addItem(item)
        self.legend.blockSignals(False)
        self._show_ticks()
        self.legend_box.setVisible(bool(self.groups))

    def _show_ticks(self) -> None:
        """The list's ticks from `outlined`; the focused song's groups say so in their tooltips."""
        self.legend.blockSignals(True)
        first = None
        for i in range(self.legend.count()):
            item = self.legend.item(i)
            name = item.data(Qt.ItemDataRole.UserRole)
            item.setCheckState(Qt.CheckState.Checked if name in self.outlined else Qt.CheckState.Unchecked)
            tip = item.toolTip().split("\n(")[0]
            if name in self._by_focus:
                tip += "\n(ticked for the focused song: untick to hide its outline)"
                first = first or item
            item.setToolTip(tip)
        self.legend.blockSignals(False)
        if first is not None:
            self.legend.scrollToItem(first)

    def _sync_focus_ticks(self) -> bool:
        """Tick the focused song's groups (outlined, listed as ticked), untick those of the song focused
        before unless ticked by hand. Only when the focused point changed, so a group unticked for the
        focused song stays unticked. True if the ticks changed."""
        row = self._row(self.state.focus) if self.state.focus is not None and len(self.ids) else -1
        if self._focus_synced[0] is self.ids and self._focus_synced[1] == row:
            return False
        self._focus_synced = (self.ids, row)
        own = self.outlined - self._by_focus
        focus = {name for name, rows in self.groups.items() if row >= 0 and row in rows} - own
        changed = focus != self._by_focus
        self.outlined, self._by_focus = own | focus, focus
        return changed

    def _save_outlined(self) -> None:
        if self._grouping():
            QSettings().setValue(f"{self.key}/outlined/{self._grouping()}", sorted(self.outlined - self._by_focus))

    def _on_legend_tick(self, item: QListWidgetItem) -> None:
        name = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.outlined.add(name)
        else:
            self.outlined.discard(name)
        self._by_focus.discard(name)           # ticked or unticked by hand: the user's now
        self._save_outlined()
        self._show_ticks()
        self._outlines_changed()

    def _outline_all(self, on: bool) -> None:
        self.outlined = set(self.groups) if on else set()
        self._by_focus = set()
        self._save_outlined()
        self._fill_legend()
        self._outlines_changed()

    def _fill(self) -> float:
        return self.fill.value() / 100

    def _outlines_changed(self) -> None:
        """Redraw the outlines after the ticked groups changed (2D or 3D)."""
        if self._dims() == 3:
            self._hulls3d()
        else:
            self._draw_hulls()

    def _show_group(self, name: str) -> None:
        rows = self.groups.get(name, [])
        if rows:
            self.state.set_shown(list(dict.fromkeys(int(self.ids[r]) for r in rows)))

    def _point_colors(self) -> list[QColor]:
        """Each song's colour for the colour mode; also sets up the colour bar."""
        mode = self.color_box.currentData()
        n = len(self.ids)
        self.bar.hide()
        if mode == "group" and self.groups:
            first: dict[int, QColor] = {}
            for name, rows in self.groups.items():
                for r in rows:
                    first.setdefault(r, self.group_colors[name])
            return [first.get(r, QColor(BASE_COLOR)) for r in range(n)]
        if mode in ("group", "plain") or self.profiles is None:
            return [QColor(BASE_COLOR)] * n
        v = self._values(mode)
        ok = np.isfinite(v)
        if not ok.any():
            return [QColor(MISSING_COLOR)] * n
        lo, hi = np.percentile(v[ok], [2, 98])
        hi = hi if hi > lo else lo + 1e-9
        cmap = pg.colormap.get(STAT_CMAP)
        rgba = cmap.map(np.clip((np.nan_to_num(v, nan=lo) - lo) / (hi - lo), 0, 1), mode="byte")
        where = " (the strip left of the matrix)" if self._dims() == 0 else ""
        self.bar.set_scale(STAT_CMAP, lo, hi, self._stat_label(mode) + where, self._fmt(mode))
        self.bar.show()
        return [QColor(*map(int, rgba[r][:3])) if ok[r] else QColor(MISSING_COLOR) for r in range(n)]

    def _draw_hulls(self) -> None:
        """Outlines of the ticked groups and of the focused song's groups."""
        for item in self.hulls:
            self.plot.removeItem(item)
        self.hulls.clear()
        if not self.groups:
            return
        names = [name for name in self.groups if name in self.outlined]
        merged: dict[frozenset, list[str]] = {}     # groups with the same songs share one outline
        for name in names:
            merged.setdefault(frozenset(self.groups[name]), []).append(name)
        for same in merged.values():
            name = " · ".join(same)
            rows = self.groups[same[0]]
            pts = outline(self.pos[rows])
            if not len(pts):
                continue
            color = self.group_colors[same[0]]
            if len(pts) == 2:
                item = pg.PlotCurveItem(pts[:, 0], pts[:, 1], pen=pg.mkPen(color, width=1.5))
            else:
                from PySide6.QtCore import QPointF

                item = _Hull(QPolygonF([QPointF(x, y) for x, y in pts]), color,
                             lambda name=same[0]: self._show_group(name), self._fill())
            item.setZValue(-5)
            what = self._what() if len(rows) != 1 else self._what()[:-1]
            item.setToolTip(f"{name}: {len(rows)} {what}\nDouble-click to show its songs")
            self.plot.addItem(item)
            self.hulls.append(item)
            top = pts[int(np.argmax(pts[:, 1]))]
            label = pg.TextItem(name, color=color, anchor=(0.5, 1.0))
            label.setFont(self._small)
            label.setPos(*top)
            label.setZValue(-4)
            self.plot.addItem(label)
            self.hulls.append(label)

    def _short(self, tid: int) -> str:
        t = self.state.project.tracks().get(tid)
        return (t.title or self.state.label(tid)) if t else self.state.label(tid)

    def _row(self, tid: int) -> int:
        """The point of a song: in sections, the one clicked last if it is that song's, else its first."""
        if self._sections is not None and 0 <= self._focused_row < len(self.ids) \
                and int(self.ids[self._focused_row]) == int(tid):
            return self._focused_row
        hit = np.flatnonzero(self.ids == int(tid))
        return int(hit[0]) if len(hit) else -1

    def _fit(self, tips: np.ndarray, keep_view: bool) -> None:
        ok = np.isfinite(self.pos).all(axis=1)
        pts = np.vstack([self.pos[ok], tips]) if len(tips) else self.pos[ok]
        if not len(pts):
            return
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        lo, hi = [float(v) for v in lo - PAD * span], [float(v) for v in hi + PAD * span]
        limit(self.plot, (lo[0], hi[0]), (lo[1], hi[1]))
        if not keep_view:
            self.plot.setRange(xRange=(lo[0], hi[0]), yRange=(lo[1], hi[1]), padding=0)

    # --- interaction ----------------------------------------------------------------------

    def _describe(self, i: int) -> str:
        tid = int(self.ids[i])
        t = self.state.project.tracks().get(tid)
        lines = [self.state.label(tid)]
        if self._sections is not None:
            a, b = self._section_span(i)
            beats = int(self._sections.ends[i] - self._sections.starts[i])
            lines[0] += f" [{self._sections.part_name(i)}]"
            lines.append(f"part {self._sections.part_name(i)}: {int(a) // 60}:{int(a) % 60:02d}–"
                         f"{int(b) // 60}:{int(b) % 60:02d} · {beats} beats")
        if t is not None:
            lines.append(" · ".join(str(v) for v in (t.album, t.year, t.genre) if v))
        if self._mode() == "axes":
            for box in self.axis_boxes[:self._dims()]:
                k = box.currentData()
                lines.append(f"{self._stat_label(k)}: {self._fmt(k)(self._values(k)[i])}")
        lines.append(f"Click: focus (again: un-pick) · double-click: play · Shift+click: to the decks · "
                     f"Ctrl+drag: pick {self._what()}")
        return "\n".join(lines)

    def _on_hover(self, _item, points, _ev) -> None:
        if len(points):
            i = int(points[0].data())
            if i != self._hover:
                self._hover = i
                QToolTip.showText(QCursor.pos(), self._describe(i), self.plot)
        elif self._hover >= 0:
            self._hover = -1
            QToolTip.hideText()

    def _on_click(self, _item, points, ev) -> None:
        if not len(points):
            return
        r = int(points[0].data())
        if ev.double():
            self._play_row(r)
        elif ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._rows_to_decks([r], replace=False)              # added to the board
        else:
            self._focus_row(r)
        ev.accept()

    def _on_picked(self, rect: QRectF) -> None:
        """Songs inside a Ctrl+dragged rectangle: show them, add them, make a selection, or audition them."""
        if self.profiles is None or len(self.pos) != len(self.ids):
            return
        ok = np.isfinite(self.pos).all(axis=1)
        inside = ok & (self.pos[:, 0] >= rect.left()) & (self.pos[:, 0] <= rect.right()) \
            & (self.pos[:, 1] >= rect.top()) & (self.pos[:, 1] <= rect.bottom())
        self._offer_picked(self.pos, inside, rect)

    def _offer_picked(self, pos: np.ndarray, inside: np.ndarray, rect: QRectF) -> None:
        """The menu for picked songs (`inside`, positions `pos` in the rectangle's coordinates)."""
        rows = np.flatnonzero(inside)
        centre = np.array([rect.center().x(), rect.center().y()])
        scale = np.array([max(rect.width(), 1e-12), max(rect.height(), 1e-12)])
        rows = rows[np.argsort(np.linalg.norm((pos[rows] - centre) / scale, axis=1))]   # central first
        picked = list(dict.fromkeys(int(t) for t in self.ids[rows]))     # songs (a section: its song)
        if not picked:
            return
        n = len(picked)
        songs = f"{n} song{'s' if n != 1 else ''}"
        menu = QMenu(self)
        menu.addAction(f"Show these {songs}", lambda: self.state.set_shown(picked))
        menu.addAction(f"Add these {songs} to the checked ones",
                       lambda: self.state.set_shown(list(dict.fromkeys(self.state.shown + picked))))
        menu.addAction(f"New selection from these {songs}…",
                       lambda: (self.state.set_shown(picked), self.state.newSelectionRequested.emit()))
        checked = [t for t in picked if t in self.state.shown]
        if checked:
            k = len(checked)
            menu.addAction(f"Uncheck these {k} song{'s' if k != 1 else ''}",
                           lambda: self.state.set_shown([t for t in self.state.shown if t not in checked]))
        if self._sections is not None:
            menu.addAction(f"Send these {len(rows)} sections to the decks"
                           + (f" (the first {MAX_DECKS})" if len(rows) > MAX_DECKS else ""),
                           lambda: self._rows_to_decks([int(r) for r in rows]))
        else:
            menu.addAction("Send to the decks" + (f" (the first {MAX_DECKS})" if n > MAX_DECKS else ""),
                           lambda: self._to_decks(picked))
        self._exec_menu(menu)

    def _exec_menu(self, menu: QMenu) -> None:
        menu.exec(QCursor.pos())

    def _to_decks(self, track_ids: list[int]) -> None:
        from ..audition import DeckSpec, typical_moment

        emb = self.state.embedding
        specs = [DeckSpec(t, typical_moment(emb, t) if emb is not None and t in emb else 0.0)
                 for t in track_ids[:MAX_DECKS]]
        self.state.send_to_decks(specs, replace=True)

    # --- 3D ------------------------------------------------------------------------------

    def _make_scene3d(self) -> None:
        from .scene3d import Scene3D

        self.scene3d = Scene3D()
        self.group3d = gfx.Group()
        self.scene3d.scene.add(self.group3d)
        self.scene3d.hovered.connect(self._on_hover3d)
        self.scene3d.clicked.connect(self._on_click3d)
        self.scene3d.doubleClicked.connect(self._on_double3d)
        self.scene3d.rectPicked.connect(self._on_rect3d)
        self.scene3d.cameraMoved.connect(lambda: self._auto() and self._size_timer.start())
        self.stack.addWidget(self.scene3d)
        self._rows3d = np.zeros(0, int)

    def shutdown(self) -> None:
        """Stop the 3D canvas's draw scheduler (before the window is torn down)."""
        if self.scene3d is not None:
            self.scene3d.close_canvas()

    def _compute_xyz(self) -> None:
        """3D positions in a box around the origin: the Map keeps one scale for all axes (distances stay
        true); the Axes layout scales each statistic to −1…1 (their units differ)."""
        self._ticks3d = []
        if self._mode() == "axes":
            raw = np.column_stack([self._values(b.currentData()) for b in self.axis_boxes])
            xyz = np.full_like(raw, np.nan)
            for k, box in enumerate(self.axis_boxes):
                v = raw[:, k]
                ok = np.isfinite(v)
                lo, hi = (np.min(v[ok]), np.max(v[ok])) if ok.any() else (0.0, 1.0)
                hi = hi if hi > lo else lo + 1e-9
                xyz[:, k] = 2 * (v - lo) / (hi - lo) - 1
                fmt = self._fmt(box.currentData())
                ticks = [lo + q * (hi - lo) for q in (0.1, 0.5, 0.9)]     # clear of the shared corners
                self._ticks3d.append([(2 * (t - lo) / (hi - lo) - 1, fmt(t)) for t in ticks])
            self._scale3d = None
        else:
            raw = self.map.coords[:, :3]
            reach = np.nanmax(np.abs(raw)) if np.isfinite(raw).any() else 1.0
            reach = reach if reach > 0 else 1.0
            xyz = raw / reach
            self._scale3d = reach
        self.xyz = xyz

    def _rgba(self, colors: list[QColor], dim: np.ndarray) -> np.ndarray:
        out = np.array([[c.redF(), c.greenF(), c.blueF(), 1.0] for c in colors], np.float32).reshape(-1, 4)
        out[dim, :3] = 0.35 * out[dim, :3] + 0.65 * BG_RGB          # dimmed without transparency
        return out

    def _text3d(self, text: str, pos, color: str, size: int = 12, anchor: str = "bottom-left",
                priority: int = 5, optional: bool = False) -> None:
        """A label of the frame (axes, ticks, arrows); shown with the names (see `_labels3d`)."""
        self._frame_labels.append(Label(tuple(float(v) for v in pos), text, color, size, anchor, priority,
                                        optional))

    def _segments3d(self, pts: np.ndarray, color, thickness: float = 1.0, opacity: float = 1.0, group=None):
        if len(pts):
            (group if group is not None else self.frame3d).add(
                gfx.Line(gfx.Geometry(positions=np.asarray(pts, np.float32).reshape(-1, 3)),
                         gfx.LineSegmentMaterial(color=color, thickness=thickness, opacity=opacity,
                                                 alpha_mode="blend")))

    def _build3d(self) -> None:
        """Rebuild the 3D scene from the current positions: the frame (axes, grid, arrows, ranges,
        medians, drop lines) and the song points, only when positions or the frame change. Colours,
        markers, outlines and labels are separate parts (`_style3d`, `_marks3d`, `_hulls3d`,
        `_labels3d`), updated on their own by `_restyle`, `_draw_marks` and `_on_focus`."""
        if self.scene3d is None or self.profiles is None or len(self.xyz) != len(self.ids):
            return
        g = self.group3d
        g.clear()
        self.frame3d, self.marks_group3d, self.hull_group3d = gfx.Group(), gfx.Group(), gfx.Group()
        g.add(self.frame3d, self.marks_group3d, self.hull_group3d)
        self._frame_labels: list[Label] = []
        self._hull_labels: list[Label] = []
        self.points3d = None
        xyz = self.xyz
        ok = np.isfinite(xyz).all(axis=1)
        rows = np.flatnonzero(ok)
        self._rows3d = rows
        axes = self._mode() == "axes"
        floor = -1.0 if axes else (float(np.nanmin(xyz[:, 2])) - 0.05 if ok.any() else -1.0)

        # Frame: the box with ticks (Axes), or axis lines through the origin (Map); a floor grid.
        if axes:
            c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
            edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(c[a] != c[b]) == 1]
            self._segments3d(np.array([[c[a], c[b]] for a, b in edges]), "#55555f")
            for k, box in enumerate(self.axis_boxes):
                for v, text in self._ticks3d[k]:
                    p = np.array([-1.0, -1.0, -1.0])
                    p[k] = v
                    self._text3d(text, p, "#8a8a96", 10, "top-right")
                end = np.array([-1.0, -1.0, -1.0])
                end[k] = 1.12
                self._text3d(f"{'XYZ'[k]}: {self._stat_label(box.currentData())}", end, "#c8c8d0", 12)
        else:
            for k in range(3):
                end = np.zeros(3)
                end[k] = 1.15
                self._segments3d(np.array([-end, end]), "#55555f")
                if self._x.shape[1]:
                    pos, neg = self.map.axis_words(k)
                    head = self.map.axis_head(k)
                    self._text3d(f"{head}: {', '.join(pos) or 'mixed'}", end, "#c8c8d0", 12)
                    if neg:
                        self._text3d(", ".join(neg), -end, "#8a8a96", 11, "top-right")
        grid = np.linspace(-1, 1, 5)
        lines = [[[v, -1, floor], [v, 1, floor]] for v in grid] + [[[-1, v, floor], [1, v, floor]] for v in grid]
        self._segments3d(np.array(lines), "#3a3a44")

        if len(rows):
            if self.drops.isChecked():
                drop = np.stack([xyz[rows], np.column_stack([xyz[rows, :2], np.full(len(rows), floor)])], axis=1)
                self._segments3d(drop, "#5a5a66", 1.0, 0.7)
            if axes and self.ranges.isChecked():
                self._ranges3d(rows)
            if axes and self.medians.isChecked():
                self._medians3d()
            n = len(rows)
            self.points3d = gfx.Points(
                gfx.Geometry(positions=xyz[rows].astype(np.float32), colors=np.ones((n, 4), np.float32),
                             sizes=np.full(n, 8.0, np.float32)),
                gfx.PointsMarkerMaterial(marker="circle", color_mode="vertex", size_mode="vertex", edge_width=1,
                                         edge_color="#121216", aa=True, pick_write=True))
            self.points3d.map_rows = rows        # rows of this object's vertices (picks may lag a rebuild)
            self.points3d.map_ids = self.ids
            g.add(self.points3d)
        if not axes and self.arrows.isChecked() and self._x.shape[1]:
            self._arrows3d()
        self._radius3d = 1.9 if axes else max(1.25, float(np.max(np.linalg.norm(xyz[rows], axis=1)))
                                              if len(rows) else 1.25)

    def _style3d(self) -> None:
        """Colours and sizes of the 3D points, updated in place (checked songs large, the others dimmed)."""
        pts = getattr(self, "points3d", None)
        if self.scene3d is None or pts is None or pts.map_ids is not self.ids:
            return
        colors, shown_ids, plain = getattr(self, "_colors_now", ([QColor(BASE_COLOR)] * len(self.ids), set(), True))
        shown = np.array([int(t) in shown_ids for t in self.ids])
        dim = ~shown if shown.any() else np.zeros(len(self.ids), bool)
        rgba = self._rgba(colors, dim)
        if plain:
            for r in np.flatnonzero(shown):
                q = self.state.color(int(self.ids[r]))
                rgba[r] = (q.redF(), q.greenF(), q.blueF(), 1.0)
        rows = pts.map_rows
        base = self._point_size(self._pixels3d(rows))
        self._drawn_size3d = base
        sizes = np.where(shown, base + CHECKED_EXTRA + 1, base).astype(np.float32)
        pts.geometry.colors.data[:] = rgba[rows]
        pts.geometry.colors.update_full()
        pts.geometry.sizes.data[:] = sizes[rows]
        pts.geometry.sizes.update_full()
        self.scene3d.request_draw()

    def _marks3d(self) -> None:
        """The ring on the focused song and the triangle on the playing one (3D)."""
        group = getattr(self, "marks_group3d", None)
        if self.scene3d is None or group is None or len(self.xyz) != len(self.ids):
            return
        group.clear()
        ok = np.isfinite(self.xyz).all(axis=1)
        self._playing = self._playing_row()
        for r, marker, color, size in ((self._row(self.state.focus), "ring", "#ffffff", 22),
                                       (self._playing, "triangle_up", "#ffd75e", 16)):
            if r >= 0 and ok[r]:
                group.add(gfx.Points(gfx.Geometry(positions=self.xyz[[r]].astype(np.float32)),
                                     gfx.PointsMarkerMaterial(marker=marker, size=size, color=color, aa=True,
                                                              render_queue=3100)))
        self.scene3d.request_draw()

    def _labels3d(self) -> None:
        """All the 3D labels: frame, outlines, then names (optional ones only where they fit)."""
        if self.scene3d is None or len(self.xyz) != len(self.ids):
            return
        ok = np.isfinite(self.xyz).all(axis=1)
        names = self._name_labels(self.xyz, ok, 11.0)
        self.scene3d.set_labels(getattr(self, "_frame_labels", []) + getattr(self, "_hull_labels", []) + names)

    def _ranges3d(self, rows: np.ndarray) -> None:
        segs = []
        for k, box in enumerate(self.axis_boxes):
            measure = box.currentData().split(".")[0]
            if measure not in SCALARS:
                continue
            v = self._values(box.currentData())
            lo_v, hi_v = self._values(f"{measure}.p10"), self._values(f"{measure}.p90")
            ok = np.isfinite(v)
            vmin, vmax = np.min(v[ok]), np.max(v[ok])
            span = vmax - vmin if vmax > vmin else 1e-9
            for r in rows:
                a, b = self.xyz[r].copy(), self.xyz[r].copy()
                a[k] = 2 * (lo_v[r] - vmin) / span - 1
                b[k] = 2 * (hi_v[r] - vmin) / span - 1
                segs.append([a, b])
        self._segments3d(np.array(segs), "#ffffff", 1.0, 0.25)

    def _medians3d(self) -> None:
        segs = []
        for k in range(3):
            v = self.xyz[:, k]
            ok = np.isfinite(v)
            if not ok.any():
                continue
            m = float(np.median(v[ok]))
            a, b = [j for j in range(3) if j != k]
            corners = []
            for ca, cb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[k], p[a], p[b] = m, ca, cb
                corners.append(p)
            segs += [[corners[i], corners[(i + 1) % 4]] for i in range(4)]
        self._segments3d(np.array(segs), "#7a7a86", 1.0, 0.6)

    def _arrows3d(self) -> None:
        m = self.map
        arrows = [(j, label) for j, label in m.arrows(6, dims=3) if np.linalg.norm(m.corr[j, :3]) > 0.3]
        reach = np.nanmax(np.abs(self.xyz), axis=0)
        tips = np.array([m.corr[j, :3] for j, _ in arrows]).reshape(-1, 3) * 0.85 * reach
        self._segments3d(np.stack([np.zeros_like(tips), tips], axis=1), "#e0b060", 1.5)
        if len(tips):
            self.frame3d.add(gfx.Points(gfx.Geometry(positions=tips.astype(np.float32)),
                                        gfx.PointsMaterial(size=5, color="#e0b060")))
        for (_j, text), tip in zip(arrows, tips):
            self._text3d(text, tip, "#e0b060", 11, priority=4, optional=True)

    def _hulls3d(self) -> None:
        """Outlines of the ticked groups and of the focused song's groups (3D), then the labels."""
        group = getattr(self, "hull_group3d", None)
        if self.scene3d is None or group is None or len(self.xyz) != len(self.ids):
            return
        group.clear()
        self._hull_labels = []
        ok = np.isfinite(self.xyz).all(axis=1)
        merged: dict[frozenset, list[str]] = {}
        for name, rows in self.groups.items():
            if name in self.outlined:
                merged.setdefault(frozenset(rows), []).append(name)
        for same in merged.values():
            rows = [r for r in self.groups[same[0]] if ok[r]]
            verts, tri, edges = outline3d(self.xyz[rows])
            if not len(verts):
                continue
            color = self.group_colors[same[0]].name()
            if len(tri):
                group.add(gfx.Mesh(
                    gfx.Geometry(positions=verts.astype(np.float32), indices=tri.astype(np.int32)),
                    gfx.MeshPhongMaterial(color=color, opacity=self._fill(), alpha_mode="blend",
                                          depth_write=False, side="both", flat_shading=True,
                                          shininess=60, specular="#505050")))
            self._segments3d(verts[edges.ravel()], color, 1.2, 0.8, group=group)
            top = verts[int(np.argmax(verts[:, 2]))]
            self._hull_labels.append(Label(tuple(float(v) for v in top), " · ".join(same), color, 11,
                                           "bottom-center", 4))
        self._labels3d()
        self.scene3d.request_draw()

    def _home3d(self) -> None:
        if self.scene3d is not None:
            self.scene3d.home(getattr(self, "_radius3d", 1.5))

    def _look(self, axis: int) -> None:
        if self.scene3d is not None:
            self.scene3d.look_along(axis, getattr(self, "_radius3d", 1.5))

    def _row3d(self, info) -> int:
        """The song row under the pointer, from a pick on any (possibly just replaced) points object."""
        obj = (info or {}).get("world_object")
        rows, ids = getattr(obj, "map_rows", None), getattr(obj, "map_ids", None)
        i = (info or {}).get("vertex_index")
        if rows is None or i is None or not 0 <= int(i) < len(rows) or ids is not self.ids:
            return -1
        return int(rows[int(i)])

    def _on_hover3d(self, info) -> None:
        r = self._row3d(info)
        if r >= 0:
            if r != self._hover:
                self._hover = r
                QToolTip.showText(QCursor.pos(), self._describe(r), self.scene3d)
        elif self._hover >= 0:
            self._hover = -1
            QToolTip.hideText()

    def _on_click3d(self, info, mods) -> None:
        r = self._row3d(info)
        if r < 0:
            return
        if "Shift" in mods:
            self._rows_to_decks([r], replace=False)
        else:
            self._focus_row(r)

    def _on_double3d(self, info) -> None:
        r = self._row3d(info)
        if r >= 0:
            self._play_row(r)

    def _on_rect3d(self, rect: QRectF) -> None:
        """Ctrl+drag in 3D: every song whose screen position falls in the rectangle, hidden ones included."""
        if self.scene3d is None or len(self.xyz) != len(self.ids):
            return
        screen = self.scene3d.project(np.nan_to_num(self.xyz, nan=np.inf))
        ok = np.isfinite(self.xyz).all(axis=1) & np.isfinite(screen).all(axis=1)
        inside = ok & (screen[:, 0] >= rect.left()) & (screen[:, 0] <= rect.right()) \
            & (screen[:, 1] >= rect.top()) & (screen[:, 1] <= rect.bottom())
        self._offer_picked(screen, inside, rect)

    # --- nearest songs ----------------------------------------------------------------------

    def _nearest_rows(self) -> tuple[int, list[tuple[int, float]]]:
        r = self._row(self.state.focus)
        if r < 0 or self._x is None or not self._x.shape[1]:
            return r, []
        return r, nearest(self._x, r, NEAREST)

    def _update_nearest(self) -> None:
        r, near = self._nearest_rows()
        self.near.clear()
        if r < 0:
            self.near_title.setText(f"Nearest {self._what()}: focus a song (click it) to list them")
            return
        self.near_title.setText(f"Nearest to <b>{self._point_name(r)}</b>")
        if not near:
            self.near_title.setText(self.near_title.text() + " (tick some measures)")
        for j, d in near:
            tid = int(self.ids[j])
            item = QTreeWidgetItem([self._point_name(j), f"{d:.2f}"])
            item.setData(0, Qt.ItemDataRole.UserRole, tid)
            item.setData(0, Qt.ItemDataRole.UserRole + 1, j)
            item.setToolTip(0, self.state.label(tid))
            self.near.addTopLevelItem(item)

    def _play_nearest(self) -> None:
        item = self.near.currentItem() or self.near.topLevelItem(0)
        if item is not None:
            self._play_row(item.data(0, Qt.ItemDataRole.UserRole + 1))

    def _nearest_to_decks(self) -> None:
        r, near = self._nearest_rows()
        if r >= 0:
            self._rows_to_decks([r] + [j for j, _ in near[:MAX_DECKS - 1]])

    # --- distance matrix --------------------------------------------------------------------

    def _draw_matrix(self) -> None:
        """Distances between every two songs in the perspective, ordered by clustering."""
        n = len(self.ids)
        if self._x is None or not n:
            return
        if n > MAX_MATRIX:
            self.matrix_bar.hide()
            self.matrix_image.clear()
            self.matrix_strip.clear()
            self.status.setText(f"The distance matrix is drawn for up to {MAX_MATRIX} {self._what()} (there are "
                                f"{n}); use a smaller selection.")
            return
        if not self._x.shape[1]:
            self.status.setText("Tick some measures in Perspective")
            return
        fresh = self._matrix is None or self._matrix[0] is not self._x
        if fresh:
            d, order = distance_matrix(self._x)
            self._matrix = (self._x, d, order)
        _, d, order = self._matrix
        shown = d[np.ix_(order, order)]
        off = shown[~np.eye(n, dtype=bool)]
        hi = float(np.percentile(off, 98)) if len(off) else 1.0
        hi = hi if hi > 0 else 1.0
        base = pg.colormap.get(STAT_CMAP)       # shared by pyqtgraph: never modify it in place
        pos, colors = base.getStops(mode="byte")
        cmap = pg.ColorMap(1.0 - pos[::-1], colors[::-1])    # reversed: near (similar) = bright
        self.matrix_image.setImage(shown.T, levels=(0, hi), autoLevels=False)
        self.matrix_image.setColorMap(cmap)
        self.matrix_image.setRect(QRectF(0, 0, n, n))
        colors, _shown, _plain = getattr(self, "_colors_now", ([QColor(BASE_COLOR)] * n, set(), True))
        strip = np.array([[[c.red(), c.green(), c.blue()] for c in (colors[i] for i in order)]], np.uint8)
        self.matrix_strip.setImage(strip, autoLevels=False, levels=(0, 255))
        width = max(1.0, n / 40)
        self.matrix_strip.setRect(QRectF(-1.5 * width, 0, width, n))
        left = self.matrix.getAxis("left")
        row_px = self.matrix.getViewBox().height() / n if n else 0
        if n <= MAX_NAMED and row_px >= 11:      # names only when rows are tall enough to read them
            label_rows(left, [self._point_name(int(i)) for i in order], self.font(), max_width=200)
            left.setStyle(showValues=True)
        else:
            left.setTicks([[]])
        limit(self.matrix, (-1.5 * width, n), (0, n))
        if fresh:
            def fit(x0=-1.5 * width, n=n):
                self.matrix.setRange(xRange=(x0, n), yRange=(0, n), padding=0)
            fit()
            QTimer.singleShot(0, fit)           # again once the page has its final size
        self.matrix_bar.set_scale(cmap, 0, hi, "distance in the perspective (bright = alike)", lambda v: f"{v:.2f}")
        self.matrix_bar.show()
        what = self._what()
        alike = f"alike in {self._items_text()}" if self._sections is None else "alike"
        self.status.setText(f"{n} {what}, ordered so that {what} {alike} sit together: bright blocks are groups of "
                            f"similar {what}. Hover for a pair; click to focus; Shift+click to send the pair to the "
                            "decks.")

    def _matrix_cell(self, scene_pos) -> tuple[int, int] | None:
        if self._matrix is None or self._dims() != 0:
            return None
        p = self.matrix.getViewBox().mapSceneToView(scene_pos)
        n = len(self._matrix[2])
        i, j = int(np.floor(p.y())), int(np.floor(p.x()))
        if 0 <= i < n and 0 <= j < n:
            order = self._matrix[2]
            return int(order[i]), int(order[j])
        return None

    def _on_matrix_hover(self, scene_pos) -> None:
        cell = self._matrix_cell(scene_pos)
        if cell is None:
            QToolTip.hideText()
            return
        a, b = cell
        d = self._matrix[1][a, b]
        QToolTip.showText(QCursor.pos(), f"{self._point_name(a)}\n↔ {self._point_name(b)}\ndistance {d:.2f}",
                          self.matrix)

    def _on_matrix_click(self, ev) -> None:
        cell = self._matrix_cell(ev.scenePos())
        if cell is None:
            return
        a, b = cell
        if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._rows_to_decks([a, b] if a != b else [a])
        elif ev.double():
            self._play_row(a)
        else:
            self._focus_row(a)
