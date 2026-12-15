"""The Statistics panel: a selection of songs in numbers (M27).

At the top, **Space** and **Songs** (as in Walks: the toolbar's space or another; all songs, the
checked ones, an artist or an album) and **Compare with** (*All music*: all the space's songs; or
nothing). Below, side by side (the divider remembered):

- **the song table**: a row per song, a column per statistic (`analysis.song_stats.STATS`, each
  header's tooltip says how it is computed), sortable; clicking a row focuses the song,
  double-clicking plays it; right-click to check the songs, copy them or export the table as CSV;
- **a view**, chosen by the buttons above it (`VIEW_TIPS` says what each shows):
  - *Distribution*: a histogram of the chosen statistic (or the column clicked in the table) over
    the selection, the comparison's in grey behind it (when the selection is not all of it), the
    selection's median and 10th–90th percentiles marked and the focused song as a line;
  - *Groups*: the chosen statistic by artist, album, genre, decade or selection (the Map's
    groupings), a box per group of `MIN_GROUP` songs or more, highest median first;
  - *Keys*: the home keys round the circle of fifths, a bar per place split by major lean, the
    comparison as an outline, the focused song's home marked;
  - *Sections*: every section pooled, its offset from its song's home and its length in beats;
  - *Profile*: each statistic's median and 10th–90th percentiles as percentiles among the
    comparison's songs, most unusual first, as many as fit.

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
from PySide6.QtCore import QPointF
from PySide6.QtGui import QBrush, QColor, QGuiApplication, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QGraphicsPolygonItem, QLabel, QMenu, QSplitter, QStackedWidget, QTableView, QToolButton, QVBoxLayout,
                               QWidget)

from ..analysis.keys import PLACES, RELATIVES, TONICS, place_name
from ..analysis.song_stats import (BY_KEY, KEYS, STATS, SongStats, bass_amounts, pooled_sections, profile,
                                   song_stats)
from ..analysis.songmap import GROUPINGS, MISSING, group_songs
from . import plot_style
from .persist import remember, restore_combo
from .space_pool import SpacePool
from .state import AppState

DIRECT = 200            # songs computed at once in the GUI thread; more go to a background job
MAX_SUMMARIES = 100     # more missing song summaries (for the bass) than this: a background job too
BINS = 30               # most histogram bins (2√n for n songs; whole numbers one bin each, up to this many)
FIXED = ("Artist", "Title", "Home key")
VIEWS = ("Distribution", "Groups", "Keys", "Sections", "Profile")
VIEW_TIPS = {
    "Distribution": "How the chosen statistic spreads over these songs: a histogram, the comparison in grey "
                    "behind, the median dashed, the 10th–90th percentiles shaded, the focused song in yellow",
    "Groups": "The chosen statistic by artist, album, genre, decade or selection: a box per group of 3 songs "
              "or more (the line spans the 10th–90th percentiles, the box the 25th–75th, the tick the median), "
              "highest first",
    "Keys": "The songs' home keys round the circle of fifths: a bar per place (a major key with its relative "
            "minor), blue for songs that lean major, orange for minor; the comparison as a grey outline, the "
            "focused song's home in yellow",
    "Sections": "Every section of these songs, pooled: how far its key lies from its song's home (steps round "
                "the circle of fifths) and how long it is in beats (multiples of 4 darker)",
    "Profile": "What sets these songs apart: each statistic's median (dot) and 10th–90th percentiles (line) "
               "placed among the comparison's songs (0–100th percentile; grey: its own 10th–90th), most "
               "unusual first",
}
SECTION_CAP = 96        # longer sections share the last bar of the lengths
GROUPS_SHOWN = 30       # the largest groups drawn in the Groups view
MIN_GROUP = 3           # songs a group needs to be drawn
SELECTION_BRUSH = QColor(91, 155, 213, 200)
MINOR_BRUSH = QColor(237, 125, 49, 200)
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
        self._pending: set[tuple] = set()
        self.stats: SongStats | None = None
        self._emb = None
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
            b.setToolTip(VIEW_TIPS[name])
            self.view_buttons.addButton(b, i)
            bar.addWidget(b)
        bar.addStretch(1)
        self.grouping = QComboBox()
        for key, label in GROUPINGS.items():
            self.grouping.addItem(label, key)
        self.grouping.setToolTip("How the Groups view groups the songs")
        remember(self.grouping, "stats/grouping")
        self.grouping_label = QLabel("By:")
        bar.addWidget(self.grouping_label)
        bar.addWidget(self.grouping)
        self.statistic = QComboBox()
        for s in STATS:
            self.statistic.addItem(s.label if s.label == s.group else f"{s.group}: {s.label}", s.key)
        self.statistic.setToolTip("The statistic the view shows (or click a column of the table)")
        remember(self.statistic, "stats/statistic")
        self.statistic_label = QLabel("Statistic:")
        bar.addWidget(self.statistic_label)
        bar.addWidget(self.statistic)
        self.against = QComboBox()
        for s in STATS:
            self.against.addItem(s.label if s.label == s.group else f"{s.group}: {s.label}", s.key)
        restore_combo(self.against, "loudness")
        self.against.setToolTip("The second statistic Show in the Map puts on the Map (its Y axis)")
        remember(self.against, "stats/against")
        self.to_map = QToolButton(text="Show in the Map")
        self.to_map.setToolTip("Put the statistic (X) and the one beside (Y) on the Map's Axes layout: every song "
                               "of the selection placed by them, in their units (the Map reads the toolbar's "
                               "space, which sections and sounds come from)")
        self.to_map.clicked.connect(self._show_in_map)
        self.against_label = QLabel("against")
        bar.addWidget(self.against_label)
        bar.addWidget(self.against)
        bar.addWidget(self.to_map)

        self.stack = QStackedWidget()
        self.texts: list[QLabel] = []
        self.dist = self._page()
        self.dist.setLabel("left", "% of songs")
        self.groups_plot = self._page()
        self.keys_plot = self._page()
        self.keys_plot.setAspectLocked(True)
        for side in ("left", "bottom", "top", "right"):
            self.keys_plot.hideAxis(side)
        self.sections_plots = pg.GraphicsLayoutWidget()
        self.offsets_plot = self.sections_plots.addPlot()
        self.lengths_plot = self.sections_plots.addPlot()
        for plot, x in ((self.offsets_plot, "steps from home round the circle of fifths"),
                        (self.lengths_plot, "section length (beats)")):
            plot_style.frame(plot)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            plot.setLabel("left", "% of sections")
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.setLabel("bottom", x)
        self.offsets_plot.getAxis("bottom").setTicks([[(k, f"{k:+d}" if k else "home") for k in range(-6, 6)]])
        self._page(self.sections_plots)
        self.profile_plot = self._page()
        self.profile_plot.setLabel("bottom", "percentile among the comparison's songs")
        self.dist_text, self.groups_text, self.keys_text, self.sections_text, self.profile_text = self.texts
        self._pooled: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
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
        self._show_controls()
        self.view_buttons.idClicked.connect(self._on_view)
        self.grouping.currentIndexChanged.connect(self._draw)
        self.pool.changed.connect(self._invalidate)
        self.compare.currentIndexChanged.connect(self._draw)
        self.statistic.currentIndexChanged.connect(self._draw)
        state.focusChanged.connect(self._on_focus)
        state.libraryChanged.connect(self._invalidate)    # AppState drops the statistics it kept

    # --- computing ---------------------------------------------------------------------------

    def _key(self, emb) -> tuple:
        return self.state.song_stats_key(emb)

    def _invalidate(self) -> None:
        self._dirty = True
        if self.isVisible():
            self._refresh()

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
        kept = self.state.cached_song_stats(emb)
        if kept is not None:
            self._show(kept)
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
        self.state.keep_song_stats(key, stats)
        emb = self.pool.embedding()
        if emb is not None and self._key(emb) == key:
            self._show(stats)

    def _show(self, stats: SongStats) -> None:
        self.stats = stats
        self._emb = self.pool.embedding()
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

    def _page(self, widget=None) -> pg.PlotWidget:
        """A view's page in the stack: a line of text above a plot (a new PlotWidget unless given)."""
        plot = widget
        if plot is None:
            plot = pg.PlotWidget()
            plot_style.frame(plot)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            plot.getPlotItem().getAxis("left").enableAutoSIPrefix(False)
        text = QLabel()
        text.setWordWrap(True)
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(text)
        pl.addWidget(plot, 1)
        self.texts.append(text)
        self.stack.addWidget(page)
        return plot

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.view_buttons.checkedId() == VIEWS.index("Profile"):
            self._draw()          # as many statistics as fit

    def _show_controls(self) -> None:
        view = VIEWS[max(self.view_buttons.checkedId(), 0)]
        self.stack.setCurrentIndex(VIEWS.index(view))
        for w in (self.statistic_label, self.statistic, self.against_label, self.against, self.to_map):
            w.setVisible(view in ("Distribution", "Groups"))
        for w in (self.grouping_label, self.grouping):
            w.setVisible(view == "Groups")

    def _show_in_map(self) -> None:
        x = self.statistic.currentData() or KEYS[0]
        y = self.against.currentData() or KEYS[1]
        self.state.mapAxesRequested.emit(f"songstat.{x}", f"songstat.{y}")

    def _on_view(self, i: int) -> None:
        QSettings().setValue("stats/view", VIEWS[i])
        self._show_controls()
        self._draw()

    def _comparing(self) -> bool:
        """Whether there is a comparison: chosen, and the songs not all of the space."""
        return (self.compare.currentData() == "all" and self.stats is not None
                and len(self.model.rows) < len(self.stats))

    def _values(self, key: str) -> tuple[np.ndarray, np.ndarray | None]:
        """The chosen statistic over the selection and over the comparison (None: nothing)."""
        col = self.stats.column(key)
        return col[self.model.rows], (col if self._comparing() else None)

    def _focus_row(self) -> int:
        focus = self.state.focus
        return self.stats.row(focus) if self.stats is not None and focus >= 0 else -1

    def _focus_text(self, value: str) -> str:
        return f"; <span style='color:#d4a017'>{self.state.label(self.state.focus)}</span> {value}"

    def _draw(self, *_):
        view = VIEWS[max(self.view_buttons.checkedId(), 0)]
        empty = self.stats is None or not len(self.model.rows)
        if empty:
            for t in self.texts:
                t.setText("")
            for plot in (self.dist, self.groups_plot, self.keys_plot, self.offsets_plot, self.lengths_plot,
                         self.profile_plot):
                plot.clear()
            return
        {"Distribution": self._draw_distribution, "Groups": self._draw_groups, "Keys": self._draw_keys,
         "Sections": self._draw_sections, "Profile": self._draw_profile}[view]()

    def _draw_distribution(self) -> None:
        plot = self.dist
        plot.clear()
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
        plot.addItem(pg.LinearRegionItem((lo, hi), movable=False, brush=QColor(91, 155, 213, 40),
                                         pen=pg.mkPen(None)))
        plot.addItem(pg.InfiniteLine(med, angle=90, pen=pg.mkPen(SELECTION_BRUSH.darker(130), width=2,
                                                                 style=Qt.PenStyle.DashLine)))
        text = (f"<b>{s.label}</b>: these {len(x)} songs' median {s.text(med)} "
                f"(10th–90th percentile {s.fmt(lo)}–{s.fmt(hi)})")
        if len(r):
            text += f"; all music {s.text(float(np.median(r)))}"
        i = self._focus_row()
        if i >= 0 and math.isfinite(self.stats.values[i, KEYS.index(key)]):
            v = float(self.stats.values[i, KEYS.index(key)])
            plot.addItem(pg.InfiniteLine(np.clip(v, edges[0], edges[-1]), angle=90, pen=FOCUS_PEN))
            text += self._focus_text(s.text(v))
        self.dist_text.setText(text)
        plot.setLabel("bottom", s.label + (f" ({s.unit})" if s.unit else ""))
        plot.setXRange(edges[0], edges[-1], padding=0.02)
        plot.enableAutoRange(axis="y")

    def _groups(self) -> dict[str, np.ndarray]:
        """The selection's groups by the chosen tag: name → rows of the statistics (no missing-tag group)."""
        by = self.grouping.currentData() or "artist"
        tids = [int(t) for t in self.stats.track_ids[self.model.rows]]
        memberships = None
        project = self.state.project
        if by == "selection":
            tracks = list(project.tracks().values())
            memberships = {sel.name: set(project.library.selection_track_ids(sel, tracks))
                           for sel in project.selections() if not sel.builtin}
        groups = group_songs(by, project.tracks(), tids, memberships)
        groups.pop(MISSING[by], None)
        return {name: self.model.rows[np.asarray(rows, int)] for name, rows in groups.items()}

    def _draw_groups(self) -> None:
        plot = self.groups_plot
        plot.clear()
        key = self.statistic.currentData() or KEYS[0]
        s = BY_KEY[key]
        col = self.stats.column(key)
        boxes = []
        for name, rows in list(self._groups().items())[:GROUPS_SHOWN]:
            v = col[rows]
            v = v[np.isfinite(v)]
            if len(v) >= MIN_GROUP:
                boxes.append((name, len(v), np.percentile(v, [10, 25, 50, 75, 90])))
        by = self.grouping.currentText().lower()
        if not boxes:
            self.groups_text.setText(f"<b>{s.label}</b> by {by}: no {by} with {MIN_GROUP} songs or more here.")
            return
        boxes.sort(key=lambda b: -b[2][2])
        n = len(boxes)
        ys = np.arange(n)[::-1].astype(float)
        p = np.array([b[2] for b in boxes])
        plot.addItem(pg.ErrorBarItem(x=p[:, 2], y=ys, left=p[:, 2] - p[:, 0], right=p[:, 4] - p[:, 2], beam=0,
                                     pen=pg.mkPen(SELECTION_BRUSH, width=1)))
        plot.addItem(pg.BarGraphItem(x0=p[:, 1], x1=p[:, 3], y=ys, height=0.6, brush=SELECTION_BRUSH, pen=None))
        plot.addItem(pg.ErrorBarItem(x=p[:, 2], y=ys, top=0.3, bottom=0.3, beam=0, pen=pg.mkPen("w", width=2)))
        if self.compare.currentData() == "all":
            ref = self.stats.column(key)
            plot.addItem(pg.InfiniteLine(float(np.nanmedian(ref)), angle=90,
                                         pen=pg.mkPen(150, 150, 150, width=1, style=Qt.PenStyle.DashLine)))
        text = f"<b>{s.label}</b> by {by}: {n} groups of {MIN_GROUP} songs or more"
        if self.compare.currentData() == "all":
            text += f"; all music's median dashed ({s.text(float(np.nanmedian(self.stats.column(key))))})"
        i = self._focus_row()
        if i >= 0 and math.isfinite(col[i]):
            plot.addItem(pg.InfiniteLine(float(col[i]), angle=90, pen=FOCUS_PEN))
            text += self._focus_text(s.text(float(col[i])))
        self.groups_text.setText(text)
        names = [(y, f"{_short(name)} ({k})") for y, (name, k, _p) in zip(ys, boxes)]
        plot.getAxis("left").setTicks([names])
        plot.setLabel("bottom", s.label + (f" ({s.unit})" if s.unit else ""))
        plot.setYRange(-0.6, n - 0.4, padding=0)
        plot.enableAutoRange(axis="x")

    def _draw_keys(self) -> None:
        plot = self.keys_plot
        plot.clear()
        rows = self.model.rows
        homes = self.stats.homes[rows]
        major = self.stats.column("major")[rows]
        keyed = homes >= 0
        n = int(keyed.sum())
        if not n:
            self.keys_text.setText("No song here has a clear home key.")
            return
        maj = np.bincount(homes[keyed & (major >= 0)], minlength=PLACES) / n
        mnr = np.bincount(homes[keyed & ~(major >= 0)], minlength=PLACES) / n
        ref = None
        if self._comparing():
            h = self.stats.homes[self.stats.homes >= 0]
            ref = np.bincount(h, minlength=PLACES) / max(len(h), 1)
        top = max((maj + mnr).max(), ref.max() if ref is not None else 0)
        r0, scale = 0.3, 0.62 / top
        i = self._focus_row()
        focus_home = int(self.stats.homes[i]) if i >= 0 else -1
        for place in range(PLACES):
            a, b = r0, r0 + maj[place] * scale
            if b > a:
                plot.addItem(_wedge(place, a, b, SELECTION_BRUSH))
            c = b + mnr[place] * scale
            if c > b:
                plot.addItem(_wedge(place, b, c, MINOR_BRUSH))
            if ref is not None and ref[place] > 0:
                plot.addItem(_wedge(place, r0, r0 + ref[place] * scale, None, pg.mkPen(170, 170, 170, width=1.5)))
            ang = math.radians(90 - 30 * place)
            label = pg.TextItem(f"{TONICS[place]}\n{RELATIVES[place]}m", anchor=(0.5, 0.5),
                                color="#ffd75e" if place == focus_home else (220, 220, 220))
            label.setPos(1.16 * math.cos(ang), 1.16 * math.sin(ang))
            plot.addItem(label)
        if focus_home >= 0:
            plot.addItem(_wedge(focus_home, 0.96, 0.98, QColor("#ffd75e"), pg.mkPen("#ffd75e", width=2)))
        common = int(np.argmax(maj + mnr))
        text = (f"<b>Home keys</b> of {n} songs: most often {home_text(common, short=False)} "
                f"({100 * (maj + mnr)[common]:.0f} %); leaning major {100 * maj.sum():.0f} %")
        if ref is not None:
            text += f" (all music {100 * float(np.mean(self.stats.column('major')[self.stats.homes >= 0] >= 0)):.0f} %)"
        if n < len(rows):
            text += f"; {len(rows) - n} without a clear key"
        if focus_home >= 0:
            text += self._focus_text(home_text(focus_home, short=False))
        self.keys_text.setText(text)
        plot.setRange(xRange=(-1.35, 1.35), yRange=(-1.35, 1.35), padding=0)

    def _pooled_of(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = (id(self.stats), rows.tobytes())
        if key not in self._pooled:
            if len(self._pooled) > 4:
                self._pooled.pop(next(iter(self._pooled)))
            self._pooled[key] = pooled_sections(self._emb, self.stats, self.stats.track_ids[rows])
        return self._pooled[key]

    def _draw_sections(self) -> None:
        for plot in (self.offsets_plot, self.lengths_plot):
            plot.clear()
        offsets, lengths = self._pooled_of(self.model.rows)
        if not len(lengths):
            self.sections_text.setText("No sections here (the space has no parts).")
            return
        ref = self._pooled_of(np.arange(len(self.stats))) if self._comparing() else None
        steps = np.arange(-6, 6)
        share = 100 * np.array([np.sum(offsets == k) for k in steps]) / max(len(offsets), 1)
        self.offsets_plot.addItem(pg.BarGraphItem(x=steps, height=share, width=0.8, brush=SELECTION_BRUSH,
                                                  pen=None))
        if ref is not None and len(ref[0]):
            rshare = 100 * np.array([np.sum(ref[0] == k) for k in steps]) / len(ref[0])
            edges = np.arange(-6.5, 6.0)
            self.offsets_plot.addItem(pg.PlotDataItem(edges, rshare, stepMode="center",
                                                      pen=pg.mkPen(170, 170, 170, width=1.5)))
        for k, v in zip(steps, share):
            if v >= 0.5:
                t = pg.TextItem(f"{v:.0f}", anchor=(0.5, 1), color=(220, 220, 220))
                t.setPos(k, v)
                self.offsets_plot.addItem(t)
        cap = SECTION_CAP
        beats = np.arange(1, cap + 1)
        clipped = np.minimum(lengths, cap)
        lshare = 100 * np.bincount(clipped, minlength=cap + 1)[1:] / len(lengths)
        four = beats % 4 == 0
        for mask, brush in ((~four, SELECTION_BRUSH), (four, SELECTION_BRUSH.darker(160))):
            self.lengths_plot.addItem(pg.BarGraphItem(x=beats[mask], height=lshare[mask], width=0.8, brush=brush,
                                                      pen=None))
        if ref is not None:
            rl = 100 * np.bincount(np.minimum(ref[1], cap), minlength=cap + 1)[1:] / len(ref[1])
            self.lengths_plot.addItem(pg.PlotDataItem(np.arange(0.5, cap + 1), rl, stepMode="center",
                                                      pen=pg.mkPen(170, 170, 170, width=1.5)))
        self.offsets_plot.setXRange(-6.5, 5.5, padding=0.02)
        self.lengths_plot.setXRange(0.5, cap + 0.5, padding=0.02)
        self.lengths_plot.getAxis("bottom").setTicks([[(b, str(b) if b < cap else f"{cap}+")
                                                       for b in range(16, cap + 1, 16)]])
        self.offsets_plot.setYRange(0, share.max() * 1.18, padding=0)
        home = np.mean(offsets == 0) if len(offsets) else math.nan
        near = np.mean(np.abs(offsets) == 1) if len(offsets) else math.nan
        text = (f"<b>{len(lengths)} sections</b> of {len(self.model.rows)} songs: at home {100 * home:.0f} %, "
                f"a fifth away {100 * near:.0f} %; a multiple of 4 beats {100 * np.mean(lengths % 4 == 0):.0f} %, "
                f"median {np.median(lengths):.0f} beats")
        if ref is not None and len(ref[0]):
            text += (f" (all music: home {100 * np.mean(ref[0] == 0):.0f} %, multiples of 4 "
                     f"{100 * np.mean(ref[1] % 4 == 0):.0f} %)")
        if len(offsets) < len(lengths):
            text += f"; {len(lengths) - len(offsets)} sections without a clear key"
        self.sections_text.setText(text)

    def _draw_profile(self) -> None:
        plot = self.profile_plot
        plot.clear()
        if not self._comparing():
            why = ("the songs are all of the space" if self.compare.currentData() == "all"
                   else "Compare with is Nothing")
            self.profile_text.setText(f"The profile sets these songs against the comparison, but {why}.")
            plot.getAxis("left").setTicks([[]])
            return
        rows = profile(self.stats.values[self.model.rows], self.stats.values)
        total = len(rows)
        fits = max(6, int(plot.height() / (self.fontMetrics().height() + 4)) - 2)
        rows = rows[:fits]
        n = len(rows)
        ys = np.arange(n)[::-1].astype(float)
        ref = self.stats.values

        def pct(j: int, v: float) -> float:
            r = ref[:, j][np.isfinite(ref[:, j])]
            return 100.0 * (np.sum(r < v) + 0.5 * np.sum(r == v)) / len(r)

        cols = [KEYS.index(r.key) for r in rows]
        mid = np.array([r.percentile for r in rows])
        lo = np.array([pct(j, r.low) for j, r in zip(cols, rows)])
        hi = np.array([pct(j, r.high) for j, r in zip(cols, rows)])
        plot.addItem(pg.LinearRegionItem((10, 90), movable=False, brush=QColor(160, 160, 160, 40),
                                         pen=pg.mkPen(None)))
        plot.addItem(pg.InfiniteLine(50, angle=90, pen=pg.mkPen(150, 150, 150, style=Qt.PenStyle.DashLine)))
        plot.addItem(pg.ErrorBarItem(x=mid, y=ys, left=mid - lo, right=hi - mid, beam=0,
                                     pen=pg.mkPen(SELECTION_BRUSH, width=2)))
        plot.addItem(pg.ScatterPlotItem(x=mid, y=ys, size=9, brush=SELECTION_BRUSH.lighter(130), pen=None))
        i = self._focus_row()
        if i >= 0:
            fx = [pct(j, float(self.stats.values[i, j])) if math.isfinite(self.stats.values[i, j]) else math.nan
                  for j in cols]
            ok = np.isfinite(fx)
            plot.addItem(pg.ScatterPlotItem(x=np.array(fx)[ok], y=ys[ok], size=8, symbol="t1",
                                            brush=pg.mkBrush("#ffd75e"), pen=None))
        names = [(y, f"{BY_KEY[r.key].label}  {BY_KEY[r.key].fmt(r.median)} ({BY_KEY[r.key].fmt(r.ref_median)})")
                 for y, r in zip(ys, rows)]
        plot.getAxis("left").setTicks([names])
        plot.setXRange(0, 100, padding=0.02)
        plot.setYRange(-0.6, n - 0.4, padding=0)
        top = rows[:3]
        apart = ", ".join(f"{BY_KEY[r.key].label.lower()} (at the {_ordinal(r.percentile)} percentile: "
                          f"{BY_KEY[r.key].text(r.median)}, all music {BY_KEY[r.key].text(r.ref_median)})"
                          for r in top)
        text = f"<b>{len(self.model.rows)} songs</b> against all music: most apart in {apart}"
        if n < total:
            text += f"; the {n} most apart of {total} statistics shown (enlarge the panel for more)"
        if i >= 0:
            text += "; the focused song as yellow triangles"
        self.profile_text.setText(text)


def _ordinal(p: float) -> str:
    n = int(round(p))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _short(name: str, n: int = 26) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


def _wedge(place: int, r0: float, r1: float, brush: QColor | None, pen=None) -> QGraphicsPolygonItem:
    """A ring sector for a place on the circle of fifths (C at the top, clockwise), 26° wide."""
    centre = math.radians(90 - 30 * place)
    angles = np.linspace(centre - math.radians(13), centre + math.radians(13), 12)
    pts = [QPointF(r1 * math.cos(a), r1 * math.sin(a)) for a in angles]
    pts += [QPointF(r0 * math.cos(a), r0 * math.sin(a)) for a in angles[::-1]]
    item = QGraphicsPolygonItem(QPolygonF(pts))
    item.setBrush(QBrush(brush) if brush is not None else QBrush(Qt.BrushStyle.NoBrush))
    p = QPen(pen if pen is not None else Qt.PenStyle.NoPen)
    p.setCosmetic(True)
    item.setPen(p)
    return item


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
        return bass_amounts(project.song_profiles(sel, progress))
    except Exception:  # noqa: BLE001 - summaries unavailable: the statistic is left missing
        return None
