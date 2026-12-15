"""The Statistics panel: a selection of songs in numbers (M27).

At the top, **Space** and **Songs** (as in Walks: the toolbar's space or another; all songs, the
checked ones, an artist or an album) and **Compare with** (*All music*: all the space's songs; or
nothing). Below, side by side (the divider remembered):

- **the song table**: a row per song, a column per statistic (`analysis.song_stats.STATS`, each
  header's tooltip says how it is computed), sortable; clicking a row focuses the song,
  double-clicking plays it; right-click to check the songs, copy them or export the table as CSV;
- **a view**, chosen by the buttons above it: *Distribution*, a histogram of the chosen statistic
  (or the column clicked in the table) over the selection, the comparison's in grey behind it (when
  the selection is not all of it), the selection's median and 10th–90th percentiles marked and the
  focused song as a line.

The statistics of a space are computed once (about 2 s for 500 songs; in the background above
`DIRECT` songs) and kept for the last few spaces; the panel computes only while visible.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSettings, QSortFilterProxyModel, Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QLabel, QMenu, QSplitter, QStackedWidget, QTableView, QToolButton, QVBoxLayout,
                               QWidget)

from ..analysis.keys import RELATIVES, TONICS, place_name
from ..analysis.song_stats import BY_KEY, KEYS, STATS, SongStats, song_stats
from . import plot_style
from .persist import remember, restore_combo
from .space_pool import SpacePool
from .state import AppState

DIRECT = 200            # songs computed at once in the GUI thread; more go to a background job
MAX_SUMMARIES = 100     # more missing song summaries (for the bass) than this: a background job too
CACHE = 4               # spaces whose statistics are kept
BINS = 30               # most histogram bins (2√n for n songs; whole numbers one bin each, up to this many)
FIXED = ("Artist", "Title", "Home key")
VIEWS = ("Distribution",)
SELECTION_BRUSH = QColor(91, 155, 213, 200)
REFERENCE_BRUSH = QColor(160, 160, 160, 90)
FOCUS_PEN = pg.mkPen("#ffd75e", width=2)
WHOLE = ("places", "sections")   # statistics that are whole numbers


def home_text(place: int, short: bool = True) -> str:
    if place < 0:
        return "–"
    return f"{TONICS[place]} / {RELATIVES[place]}m" if short else place_name(place)


class StatsModel(QAbstractTableModel):
    """The selection's songs (rows) by statistic (columns after Artist, Title and Home key)."""

    SORT = Qt.ItemDataRole.UserRole + 1
    TRACK = Qt.ItemDataRole.UserRole + 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stats: SongStats | None = None
        self.rows = np.zeros(0, int)
        self.meta: list[tuple[str, str]] = []

    def set_rows(self, stats: SongStats | None, rows: np.ndarray, meta: list[tuple[str, str]]) -> None:
        self.beginResetModel()
        self.stats, self.rows, self.meta = stats, np.asarray(rows, int), meta
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(FIXED) + len(STATS)

    def track_id(self, row: int) -> int:
        return int(self.stats.track_ids[self.rows[row]])

    def value(self, row: int, col: int) -> float:
        return float(self.stats.values[self.rows[row], col - len(FIXED)])

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or self.stats is None:
            return None
        r, c = index.row(), index.column()
        i = self.rows[r]
        if role == self.TRACK:
            return self.track_id(r)
        if c < len(FIXED):
            home = int(self.stats.homes[i])
            if role == Qt.ItemDataRole.DisplayRole:
                return self.meta[r][c] if c < 2 else home_text(home)
            if role == self.SORT:
                return self.meta[r][c].lower() if c < 2 else (home if home >= 0 else 99)
            if role == Qt.ItemDataRole.ToolTipRole and c == 2:
                return home_text(home, short=False) if home >= 0 else "No clear key"
            return None
        v = self.value(r, c)
        s = STATS[c - len(FIXED)]
        if role == Qt.ItemDataRole.DisplayRole:
            return s.fmt(v)
        if role == self.SORT:
            return v if math.isfinite(v) else -math.inf
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(self, section: int, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation != Qt.Orientation.Horizontal:
            return None
        if section < len(FIXED):
            if role == Qt.ItemDataRole.DisplayRole:
                return FIXED[section]
            if role == Qt.ItemDataRole.ToolTipRole and section == 2:
                return ("The most common key of the song's clear beats: a place on the circle of fifths, a major "
                        "key with its relative minor (sorted round the circle: C, G, D…)")
            return None
        s = STATS[section - len(FIXED)]
        if role == Qt.ItemDataRole.DisplayRole:
            return s.label + (f" ({s.unit})" if s.unit else "")
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{s.group}: {s.tip}"
        return None


class StatsPanel(QWidget):
    def __init__(self, state: AppState, jobs, parent=None):
        super().__init__(parent)
        self.state, self.jobs = state, jobs
        self._cache: dict[tuple, SongStats] = {}
        self._pending: set[tuple] = set()
        self.stats: SongStats | None = None
        self._dirty = True

        self.pool = SpacePool(state, "stats", "the statistics", self)
        self.pool.space.setToolTip("The space the statistics are read from (its sections, sound states and form "
                                   "measures; keys, tempo and sound are the same in any space)")
        self.pool.pool.setToolTip("The songs counted: all songs of the space, the checked ones, an artist or an "
                                  "album (type to search)")
        self.compare = QComboBox()
        self.compare.addItem("All music (the space's songs)", "all")
        self.compare.addItem("Nothing", "none")
        self.compare.setToolTip("What the selection is set against in the views")
        remember(self.compare, "stats/compare")

        self.model = StatsModel(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(StatsModel.SORT)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.sectionClicked.connect(self._on_header)
        header.sortIndicatorChanged.connect(self._save_sort)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.table.clicked.connect(self._on_click)
        self.table.doubleClicked.connect(self._on_double)
        self.table.setToolTip("The selection's songs: click a header to sort (and to show that statistic in the "
                              "view), click a song to focus it, double-click to play it, right-click to check, "
                              "copy or export")

        self.view_buttons = QButtonGroup(self)
        bar = QHBoxLayout()
        for i, name in enumerate(VIEWS):
            b = QToolButton(text=name, checkable=True, autoRaise=True)
            self.view_buttons.addButton(b, i)
            bar.addWidget(b)
        bar.addStretch(1)
        self.statistic = QComboBox()
        for s in STATS:
            self.statistic.addItem(s.label if s.label == s.group else f"{s.group}: {s.label}", s.key)
        self.statistic.setToolTip("The statistic the view shows (or click a column of the table)")
        remember(self.statistic, "stats/statistic")
        bar.addWidget(QLabel("Statistic:"))
        bar.addWidget(self.statistic)

        self.dist = pg.PlotWidget()
        plot_style.frame(self.dist)
        self.dist.setMouseEnabled(x=False, y=False)
        self.dist.hideButtons()
        self.dist.setLabel("left", "% of songs")
        self.dist.getPlotItem().getAxis("left").enableAutoSIPrefix(False)
        self.dist_text = QLabel()
        self.dist_text.setWordWrap(True)
        dist_page = QWidget()
        dl = QVBoxLayout(dist_page)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(self.dist_text)
        dl.addWidget(self.dist, 1)
        self.stack = QStackedWidget()
        self.stack.addWidget(dist_page)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addLayout(bar)
        rl.addWidget(self.stack, 1)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(self.table)
        self.split.addWidget(right)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 2)
        self.split.setChildrenCollapsible(False)
        remember(self.split, "stats/split")
        self.status = QLabel()
        self.status.setStyleSheet("color: gray;")
        top = QHBoxLayout()
        for label, w in (("Space:", self.pool.space), ("Songs:", self.pool.pool), ("Compare with:", self.compare)):
            top.addWidget(QLabel(label))
            top.addWidget(w, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.split, 1)
        layout.addWidget(self.status)

        view = QSettings().value("stats/view", VIEWS[0])
        self.view_buttons.button(VIEWS.index(view) if view in VIEWS else 0).setChecked(True)
        self.view_buttons.idClicked.connect(self._on_view)
        self.pool.changed.connect(self._invalidate)
        self.compare.currentIndexChanged.connect(self._draw)
        self.statistic.currentIndexChanged.connect(self._draw)
        state.focusChanged.connect(self._on_focus)
        state.libraryChanged.connect(self._clear_cache)

    # --- computing ---------------------------------------------------------------------------

    def _key(self, emb) -> tuple:
        return (self.state.sel, emb.name, len(emb.coords), id(emb))

    def _invalidate(self) -> None:
        self._dirty = True
        if self.isVisible():
            self._refresh()

    def _clear_cache(self) -> None:
        self._cache.clear()
        self._invalidate()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._dirty:
            self._refresh()

    def _refresh(self) -> None:
        emb = self.pool.embedding()
        if emb is None:
            self.stats = None
            self.model.set_rows(None, np.zeros(0, int), [])
            self.status.setText("No space.")
            self._draw()
            return
        self._dirty = False
        key = self._key(emb)
        if key in self._cache:
            self._show(self._cache[key])
            return
        project, sel = self.state.project, self.state.sel
        stale = project.profile_store.stale(project.selection_ids(sel))
        if len(emb.track_ids) <= DIRECT and len(stale) <= MAX_SUMMARIES:
            self._done(key, song_stats(emb, _bass(project, sel)))
            return
        if key in self._pending:
            return
        self._pending.add(key)
        self.status.setText(f"Computing the statistics of {len(emb.track_ids)} songs…")

        def job(project, progress, emb=emb, sel=sel):
            return song_stats(emb, _bass(project, sel, progress))

        self.jobs.submit("Song statistics", job, lambda result, key=key: self._done(key, result))

    def _done(self, key: tuple, stats: SongStats) -> None:
        self._pending.discard(key)
        self._cache[key] = stats
        while len(self._cache) > CACHE:
            self._cache.pop(next(iter(self._cache)))
        emb = self.pool.embedding()
        if emb is not None and self._key(emb) == key:
            self._show(stats)

    def _show(self, stats: SongStats) -> None:
        self.stats = stats
        ids = self.pool.pool_ids()
        rows = np.arange(len(stats)) if ids is None else stats.rows_of(ids)
        tracks = self.state.project.tracks()
        meta = []
        for i in rows:
            t = tracks.get(int(stats.track_ids[i]))
            meta.append((getattr(t, "artist", "") or "", getattr(t, "title", "") or f"#{int(stats.track_ids[i])}"))
        header = self.table.horizontalHeader()
        sort = (header.sortIndicatorSection(), header.sortIndicatorOrder())
        self.model.set_rows(stats, rows, meta)
        if not self.table.property("sized"):
            self.table.resizeColumnsToContents()
            for c in (0, 1):
                self.table.setColumnWidth(c, min(self.table.columnWidth(c), 220))
            self.table.setProperty("sized", True)
            saved = QSettings().value("stats/sort")
            if saved:
                try:
                    col, order = (int(x) for x in str(saved).split(":"))
                    sort = (col, Qt.SortOrder(order))
                except ValueError:
                    pass
        if sort[0] >= 0:
            self.table.sortByColumn(sort[0], sort[1])
        missing = int(np.sum(stats.homes[rows] < 0))
        self.status.setText(f"{len(rows)} songs" + (f" · {missing} without a clear key" if missing else ""))
        self._on_focus(self.state.focus, select=True)
        self._draw()

    # --- the table ---------------------------------------------------------------------------

    def _tid(self, index: QModelIndex) -> int:
        return int(self.proxy.data(index, StatsModel.TRACK)) if index.isValid() else -1

    def _on_click(self, index: QModelIndex) -> None:
        tid = self._tid(index)
        if tid >= 0:
            self.state.set_focus(tid)

    def _on_double(self, index: QModelIndex) -> None:
        tid = self._tid(index)
        if tid >= 0:
            self.state.set_focus(tid)
            self.state.request_seek(tid, 0.0)

    def _on_header(self, section: int) -> None:
        if section >= len(FIXED):
            restore_combo(self.statistic, STATS[section - len(FIXED)].key)

    def _save_sort(self, section: int, order) -> None:
        QSettings().setValue("stats/sort", f"{section}:{int(order.value) if hasattr(order, 'value') else int(order)}")

    def _selected_ids(self) -> list[int]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self._tid(self.proxy.index(r, 0)) for r in rows]

    def _menu(self, pos) -> None:
        ids = self._selected_ids()
        menu = QMenu(self)
        check = menu.addAction(f"Check these {len(ids)} songs" if len(ids) != 1 else "Check this song")
        check.setEnabled(bool(ids))
        copy = menu.addAction("Copy")
        copy.setEnabled(bool(ids))
        menu.addSeparator()
        export = menu.addAction("Export CSV…")
        chosen = menu.exec(self.table.viewport().mapToGlobal(pos))
        if chosen is check:
            shown = list(self.state.shown)
            self.state.set_shown(shown + [t for t in ids if t not in shown])
        elif chosen is copy:
            QGuiApplication.clipboard().setText(self.table_text(ids, "\t"))
        elif chosen is export:
            self._export()

    def table_text(self, ids: list[int] | None = None, sep: str = ",") -> str:
        """The table (its sorted rows; only `ids` if given) as text: values unformatted, units in the header."""
        out = io.StringIO()
        w = csv.writer(out, delimiter=sep, lineterminator="\n")
        w.writerow(["Artist", "Title", "Home key"] + [s.label + (f" ({s.unit})" if s.unit else "") for s in STATS])
        keep = None if ids is None else set(ids)
        for r in range(self.proxy.rowCount()):
            src = self.proxy.mapToSource(self.proxy.index(r, 0)).row()
            tid = self.model.track_id(src)
            if keep is not None and tid not in keep:
                continue
            i = self.model.rows[src]
            artist, title = self.model.meta[src]
            vals = ["" if not math.isfinite(v) else f"{v:.6g}" for v in self.stats.values[i]]
            w.writerow([artist, title, home_text(int(self.stats.homes[i]), short=False)] + vals)
        return out.getvalue()

    def _export(self) -> None:
        start = QSettings().value("stats/export_dir", str(Path.home()))
        path, _ = QFileDialog.getSaveFileName(self, "Export the statistics", str(Path(start) / "statistics.csv"),
                                              "CSV (*.csv)")
        if path:
            QSettings().setValue("stats/export_dir", str(Path(path).parent))
            Path(path).write_text(self.table_text(), encoding="utf-8")

    def _on_focus(self, track_id: int, select: bool = True) -> None:
        if self.stats is None:
            return
        if select and track_id >= 0:
            for r in range(self.proxy.rowCount()):
                if self._tid(self.proxy.index(r, 0)) == track_id:
                    self.table.selectRow(r)
                    self.table.scrollTo(self.proxy.index(r, 0), QAbstractItemView.ScrollHint.EnsureVisible)
                    break
        self._draw()

    # --- views -------------------------------------------------------------------------------

    def _on_view(self, i: int) -> None:
        QSettings().setValue("stats/view", VIEWS[i])
        self.stack.setCurrentIndex(i)
        self._draw()

    def _values(self, key: str) -> tuple[np.ndarray, np.ndarray | None]:
        """The chosen statistic over the selection and over the comparison (None: nothing)."""
        col = self.stats.column(key)
        sel = col[self.model.rows]
        compare = self.compare.currentData() == "all" and len(self.model.rows) < len(col)
        ref = col if compare else None   # all the space's songs chosen: nothing to compare with
        return sel, ref

    def _draw(self, *_):
        if self.view_buttons.checkedId() == 0:
            self._draw_distribution()

    def _draw_distribution(self) -> None:
        plot = self.dist
        plot.clear()
        if self.stats is None or not len(self.model.rows):
            self.dist_text.setText("")
            return
        key = self.statistic.currentData() or KEYS[0]
        s = BY_KEY[key]
        sel, ref = self._values(key)
        x = sel[np.isfinite(sel)]
        r = ref[np.isfinite(ref)] if ref is not None else np.zeros(0)
        if not len(x):
            self.dist_text.setText(f"{s.label}: no values for these songs.")
            return
        bins = int(np.clip(math.ceil(2 * math.sqrt(max(len(x), len(r)))), 8, BINS))
        edges = histogram_edges(np.concatenate([x, r]), whole=key in WHOLE, bins=bins)
        width = float(np.diff(edges).mean())
        if len(r):
            h = 100 * np.histogram(np.clip(r, edges[0], edges[-1]), edges)[0] / len(r)
            plot.addItem(pg.PlotDataItem(edges, h, stepMode="center", fillLevel=0, brush=REFERENCE_BRUSH,
                                         pen=pg.mkPen(150, 150, 150)))
        h = 100 * np.histogram(np.clip(x, edges[0], edges[-1]), edges)[0] / len(x)
        plot.addItem(pg.BarGraphItem(x=(edges[:-1] + edges[1:]) / 2, height=h, width=width * 0.8,
                                     brush=SELECTION_BRUSH, pen=None))
        lo, med, hi = np.percentile(x, [10, 50, 90])
        region = pg.LinearRegionItem((lo, hi), movable=False, brush=QColor(91, 155, 213, 40), pen=pg.mkPen(None))
        plot.addItem(region)
        plot.addItem(pg.InfiniteLine(med, angle=90, pen=pg.mkPen(SELECTION_BRUSH.darker(130), width=2,
                                                                 style=Qt.PenStyle.DashLine)))
        text = (f"<b>{s.label}</b>: these {len(x)} songs' median {s.text(med)} "
                f"(10th–90th percentile {s.fmt(lo)}–{s.fmt(hi)})")
        if len(r):
            text += f"; all music {s.text(float(np.median(r)))}"
        focus = self.state.focus
        i = self.stats.row(focus) if focus >= 0 else -1
        if i >= 0 and math.isfinite(self.stats.values[i, KEYS.index(key)]):
            v = float(self.stats.values[i, KEYS.index(key)])
            plot.addItem(pg.InfiniteLine(np.clip(v, edges[0], edges[-1]), angle=90, pen=FOCUS_PEN))
            text += f"; <span style='color:#d4a017'>{self.state.label(focus)}</span> {s.text(v)}"
        self.dist_text.setText(text)
        plot.setLabel("bottom", s.label + (f" ({s.unit})" if s.unit else ""))
        plot.setXRange(edges[0], edges[-1], padding=0.02)
        plot.enableAutoRange(axis="y")


def histogram_edges(values: np.ndarray, whole: bool = False, bins: int = BINS) -> np.ndarray:
    """Bin edges over the values' 1st–99th percentiles (outliers go to the end bins); whole numbers
    one bin each when few enough."""
    values = values[np.isfinite(values)]
    if not len(values):
        return np.array([0.0, 1.0])
    lo, hi = np.percentile(values, [1, 99]) if len(values) >= 20 else (values.min(), values.max())
    if whole:
        lo, hi = math.floor(values.min()), math.ceil(values.max())
        if hi - lo + 1 <= bins:
            return np.arange(lo - 0.5, hi + 1.0, 1.0)
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    return np.linspace(lo, hi, bins + 1)


def _bass(project, sel: int, progress=None) -> dict[int, float] | None:
    """Each song's bass amount from the song summaries (computing missing ones), or None."""
    try:
        profiles = project.song_profiles(sel, progress)
        return dict(zip((int(t) for t in profiles.track_ids), profiles.column("bass.amount").astype(float)))
    except Exception:  # noqa: BLE001 - summaries unavailable: the statistic is left missing
        return None
