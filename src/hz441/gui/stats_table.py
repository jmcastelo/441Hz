"""The table of the Statistics panel (`StatsTable`): a row per song, a column per statistic (`analysis.song_stats.STATS`, each
header's tooltip says how it is computed), sortable.

It shows the columns it is told (`show_columns`), after the artist and the title; those of the parts only once some song has been
separated. A click on a song, a double-click, a click on a header and a choice in its menus are told by signals: the panel acts.
What is copied or exported is what is shown, in its order; all the columns can be exported too.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSettings, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QAbstractItemView, QFileDialog, QHeaderView, QMenu, QTableView

from ..analysis.keys import RELATIVES, TONICS, place_name
from ..analysis.song_stats import FROM_PARTS, KEYS, STATS, SongStats
from .stats_columns import COLUMNS, HOME, HOME_TIP

FIXED = ("Artist", "Title", "Home key")
KEYS_SHOWN = ("artist", "title", HOME, *KEYS)       # a name for every column: what is chosen, and the setting of the order
WIDEST = 220                        # px, of an artist or a title at first


def on_two_lines(name: str) -> str:
    """A name of several words broken where the two lines are most even: a column takes the room of its values, not of its name."""
    words = name.split(" ")
    broken = [" ".join(words[:k]) + "\n" + " ".join(words[k:]) for k in range(1, len(words))]
    return min(broken, key=lambda text: max(map(len, text.split("\n"))), default=name)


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

    @staticmethod
    def name(col: int, unit: bool = False) -> str:
        """What a column is called, with its `unit` in brackets."""
        if col < len(FIXED):
            return FIXED[col]
        s = STATS[col - len(FIXED)]
        return f"{s.label} ({s.unit})" if unit and s.unit else s.label

    def plain(self, row: int, col: int) -> str:
        """What a cell holds, unformatted: for a file."""
        if col < 2:
            return self.meta[row][col]
        if col < len(FIXED):
            return home_text(int(self.stats.homes[self.rows[row]]), short=False)
        v = self.value(row, col)
        return f"{v:.6g}" if math.isfinite(v) else ""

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
                return on_two_lines(self.name(section))
            if role == Qt.ItemDataRole.ToolTipRole and section == 2:
                return HOME_TIP
            return None
        s = STATS[section - len(FIXED)]
        if role == Qt.ItemDataRole.DisplayRole:
            return on_two_lines(self.name(section, unit=True))
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{s.group}: {s.tip}"
        return None


class StatsTable(QTableView):
    songClicked = Signal(int)
    songDoubleClicked = Signal(int)
    checkRequested = Signal(list)           # songs to be checked
    statisticClicked = Signal(str)          # the key of the column clicked
    hideRequested = Signal(str)             # … of the column to be hidden
    orderChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.songs = StatsModel(self)
        self.sorted = QSortFilterProxyModel(self)
        self.sorted.setSourceModel(self.songs)
        self.sorted.setSortRole(StatsModel.SORT)
        self.setModel(self.sorted)
        self._chosen: tuple[str, ...] = COLUMNS
        self._sized: set[int] = set()       # the columns that have been given a width
        self.setSortingEnabled(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.sectionClicked.connect(self._on_header)
        header.sortIndicatorChanged.connect(self._on_order)
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._header_menu)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.clicked.connect(lambda index: self.songClicked.emit(self.track_id(index)))
        self.doubleClicked.connect(lambda index: self.songDoubleClicked.emit(self.track_id(index)))
        self.setToolTip("The selection's songs: click a header to sort (and to show that statistic in the view), right-click it to "
                        "hide the column; click a song to focus it, double-click to play it, right-click to check, copy or export")
        saved = str(QSettings().value("stats/sort") or "").split(":")
        known = len(saved) == 2 and saved[0] in KEYS_SHOWN and saved[1] in ("0", "1")
        key, order = saved if known else ("artist", "0")
        self.sortByColumn(KEYS_SHOWN.index(key), Qt.SortOrder(int(order)))

    # --- what is shown -----------------------------------------------------------------------

    def show_songs(self, stats: SongStats | None, rows: np.ndarray, meta: list[tuple[str, str]]) -> None:
        """The songs at these `rows` of the statistics, with the (artist, title) of each; the order stays."""
        self.songs.set_rows(stats, rows, meta)
        self._show_columns()

    def show_columns(self, keys: tuple[str, ...]) -> None:
        """Show these columns (of `stats_columns.COLUMNS`) after the artist and the title."""
        self._chosen = tuple(keys)
        self._show_columns()

    def known(self) -> tuple[str, ...]:
        """The columns there is something to show in: those of the parts wait for a song that has been separated."""
        stats = self.songs.stats
        if stats is None:
            return COLUMNS
        return tuple(key for key in COLUMNS if key not in FROM_PARTS or np.isfinite(stats.column(key)).any())

    def columns(self) -> tuple[str, ...]:
        """The columns shown, but for the artist and the title."""
        known = self.known()
        return tuple(key for key in COLUMNS if key in self._chosen and key in known)

    def _show_columns(self) -> None:
        shown = self.columns()
        for c, key in enumerate(KEYS_SHOWN):
            on = c < 2 or key in shown
            self.setColumnHidden(c, not on)
            if on and c not in self._sized and self.songs.rowCount():
                self.resizeColumnToContents(c)
                if c < 2:
                    self.setColumnWidth(c, min(self.columnWidth(c), WIDEST))
                self._sized.add(c)

    def order(self) -> str:
        """The column the songs are in order of ("" if none), shown or not."""
        c = self.horizontalHeader().sortIndicatorSection()
        return KEYS_SHOWN[c] if 0 <= c < len(KEYS_SHOWN) else ""

    def name_of(self, key: str) -> str:
        return self.songs.name(KEYS_SHOWN.index(key))

    # --- the songs ---------------------------------------------------------------------------

    def track_id(self, index: QModelIndex) -> int:
        return int(self.sorted.data(index, StatsModel.TRACK)) if index.isValid() else -1

    def track_ids(self) -> list[int]:
        """Every song, in order."""
        return [self.track_id(self.sorted.index(r, 0)) for r in range(self.sorted.rowCount())]

    def selected_ids(self) -> list[int]:
        rows = sorted({index.row() for index in self.selectionModel().selectedRows()})
        return [self.track_id(self.sorted.index(r, 0)) for r in rows]

    def select_song(self, track_id: int) -> None:
        """Select its row, if it is there, and bring it into view."""
        for r, tid in enumerate(self.track_ids()):
            if tid == track_id:
                self.selectRow(r)
                self.scrollTo(self.sorted.index(r, 0), QAbstractItemView.ScrollHint.EnsureVisible)
                return

    # --- the mouse ---------------------------------------------------------------------------

    def _on_header(self, section: int) -> None:
        if section >= len(FIXED):
            self.statisticClicked.emit(KEYS_SHOWN[section])

    def _on_order(self, section: int, order: Qt.SortOrder) -> None:
        if 0 <= section < len(KEYS_SHOWN):
            QSettings().setValue("stats/sort", f"{KEYS_SHOWN[section]}:{order.value}")
        self.orderChanged.emit()

    def _open(self, menu: QMenu, at) -> None:
        if menu.actions():
            menu.exec(at)
        menu.deleteLater()

    def _header_menu(self, pos) -> None:
        header = self.horizontalHeader()
        self._open(self.menu_of_column(header.logicalIndexAt(pos)), header.mapToGlobal(pos))

    def menu_of_column(self, section: int) -> QMenu:
        """To hide a column; empty for the names of the songs, and for the last column."""
        menu = QMenu(self)
        if section >= 2 and len(self.columns()) > 1:
            menu.addAction(f"Hide {self.songs.name(section)}").triggered.connect(lambda: self.hideRequested.emit(KEYS_SHOWN[section]))
        return menu

    def _menu(self, pos) -> None:
        self._open(self.menu_of_songs(), self.viewport().mapToGlobal(pos))

    def menu_of_songs(self) -> QMenu:
        """What can be done with the songs selected, and with the table."""
        ids = self.selected_ids()
        menu = QMenu(self)
        check = menu.addAction(f"Check these {len(ids)} songs" if len(ids) != 1 else "Check this song")
        check.triggered.connect(lambda: self.checkRequested.emit(ids))
        copy = menu.addAction("Copy")
        copy.triggered.connect(lambda: QGuiApplication.clipboard().setText(self.text(ids, "\t")))
        for act in (check, copy):
            act.setEnabled(bool(ids))
        menu.addSeparator()
        menu.addAction("Export CSV…").triggered.connect(lambda: self.export())
        menu.addAction("Export CSV with all columns…").triggered.connect(lambda: self.export(COLUMNS))
        return menu

    # --- as text -----------------------------------------------------------------------------

    def text(self, ids: list[int] | None = None, sep: str = ",", columns: tuple[str, ...] | None = None) -> str:
        """The songs in order (only `ids` if given) with the columns shown (or `columns`) as text: values unformatted, their units
        in the header."""
        shown = self.columns() if columns is None else columns
        at = [c for c, key in enumerate(KEYS_SHOWN) if c < 2 or key in shown]
        out = io.StringIO()
        w = csv.writer(out, delimiter=sep, lineterminator="\n")
        w.writerow([self.songs.name(c, unit=True) for c in at])
        keep = None if ids is None else set(ids)
        for r in range(self.sorted.rowCount()):
            row = self.sorted.mapToSource(self.sorted.index(r, 0)).row()
            if keep is None or self.songs.track_id(row) in keep:
                w.writerow([self.songs.plain(row, c) for c in at])
        return out.getvalue()

    def export(self, columns: tuple[str, ...] | None = None) -> None:
        start = QSettings().value("stats/export_dir", str(Path.home()))
        path, _ = QFileDialog.getSaveFileName(self, "Export the statistics", str(Path(start) / "statistics.csv"), "CSV (*.csv)")
        if path:
            QSettings().setValue("stats/export_dir", str(Path(path).parent))
            Path(path).write_text(self.text(columns=columns), encoding="utf-8")
