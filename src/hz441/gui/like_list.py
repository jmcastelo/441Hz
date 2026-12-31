"""The songs that a mixed walk could be like, in a list (`like_dialog`): how well each can be followed, how long it is, and its sections, drawn in the
colours that they have elsewhere. It grows while more becomes known (`like_songs`), the best first.
"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, QRectF, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QHeaderView, QLineEdit, QPushButton, QStyledItemDelegate, QTableView, QVBoxLayout, QWidget

from ..wish_words import clock
from .like_songs import LikeSong
from .wish_paint import letter_colour

COLUMNS = ("Song", "Can be followed", "Length", "Sections")
SONG, WELL, LENGTH, SECTIONS = range(4)
TIPS = {WELL: "For about how much of the time the walk's harmony can have the chords of this song: from how well five other songs do it, four bars "
              "after four bars",
        SECTIONS: "As the portrait of the song shows them: the same letter where the same comes back"}
GOOD = 0.7                  # what can be followed so well is good enough for *Any good one*; more than half of the songs are
AT_LEAST = 10               # and so many are always among them
SORT, ITSELF = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1
Index = QModelIndex | QPersistentModelIndex


class LikeModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.songs: list[LikeSong] = []

    def show_songs(self, songs: list[LikeSong]) -> None:
        """These; if some are new, they come after those that were there."""
        had = len(self.songs)
        if self.songs != songs[:had]:
            self.beginResetModel()
            self.songs = list(songs)
            self.endResetModel()
        elif len(songs) > had:
            self.beginInsertRows(QModelIndex(), had, len(songs) - 1)
            self.songs = list(songs)
            self.endInsertRows()

    def rowCount(self, parent: Index = QModelIndex()) -> int:  # noqa: N802, B008 - Qt API
        return 0 if parent.isValid() else len(self.songs)

    def columnCount(self, parent: Index = QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation == Qt.Orientation.Horizontal:
            return COLUMNS[section] if role == Qt.ItemDataRole.DisplayRole else TIPS.get(section) if role == Qt.ItemDataRole.ToolTipRole else None
        return None

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole):
        song, column = self.songs[index.row()], index.column()
        name = f"{song.artist} – {song.title}" if song.artist else song.title
        if role == Qt.ItemDataRole.DisplayRole:
            return (name, "no chords" if math.isnan(song.well) else f"{100 * song.well:.0f} %", clock(song.seconds + 0.5), "")[column]
        if role == SORT:
            return (name.casefold(), -1.0 if math.isnan(song.well) else song.well, song.seconds, len(song.passages))[column]
        if role == ITSELF:
            return song
        if role == Qt.ItemDataRole.TextAlignmentRole and column in (WELL, LENGTH):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role == Qt.ItemDataRole.ToolTipRole:
            return " ".join(letter for letter, _ in song.passages) if column == SECTIONS else name if column == SONG else None
        return None


class SectionsPainter(QStyledItemDelegate):
    """The sections of a song, side by side, as long as they last in it."""

    def paint(self, painter: QPainter, option, index: Index) -> None:
        super().paint(painter, option, index)
        song = index.data(ITSELF)
        box = QRectF(option.rect).adjusted(4, 4, -4, -4)
        scale, x = box.width() / max(sum(seconds for _, seconds in song.passages), 1e-6), box.left()
        painter.save()
        painter.setClipRect(option.rect)
        for letter, seconds in song.passages:
            piece, colour = QRectF(x, box.top(), max(seconds * scale - 1, 1), box.height()), letter_colour(letter)
            painter.fillRect(piece, colour)
            if piece.width() > painter.fontMetrics().horizontalAdvance(letter) + 2:
                painter.setPen(QColor("black" if colour.lightnessF() > 0.45 else "white"))
                painter.drawText(piece, Qt.AlignmentFlag.AlignCenter, letter)
            x += seconds * scale
        painter.restore()


class _Found(QSortFilterProxyModel):
    """Those with every word of the search in their name, in any order."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.words: list[str] = []
        self.setSortRole(SORT)

    def look_for(self, text: str) -> None:
        self.beginFilterChange()
        self.words = text.casefold().split()
        self.endFilterChange()

    def filterAcceptsRow(self, row: int, parent: Index) -> bool:  # noqa: N802 - Qt API
        name = self.sourceModel().index(row, SONG, parent).data(SORT)
        return all(word in name for word in self.words)


class LikeList(QWidget):
    chosen = Signal(int)            # a song (its track id), or -1
    taken = Signal(int)             # and that is it: a double click

    def __init__(self, parent=None):
        super().__init__(parent)
        self.model, self.found, self.table = LikeModel(self), _Found(self), QTableView()
        self.search, self.any = QLineEdit(placeholderText="Search"), QPushButton("Any good one")
        self.search.setClearButtonEnabled(True)
        self.any.setToolTip(f"One by chance among the songs that can be followed for {100 * GOOD:.0f} % of the time or more")
        self.found.setSourceModel(self.model)
        self.table.setModel(self.found)
        self._painter = SectionsPainter(self.table)
        self.table.setItemDelegateForColumn(SECTIONS, self._painter)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(WELL, Qt.SortOrder.DescendingOrder)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 10)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(SONG, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(SECTIONS, QHeaderView.ResizeMode.Stretch)
        header.setHighlightSections(False)
        for column, letters in ((SONG, 38), (WELL, 18), (LENGTH, 9)):
            self.table.setColumnWidth(column, letters * self.fontMetrics().averageCharWidth())
        line = QHBoxLayout()
        line.addWidget(self.search, 1)
        line.addWidget(self.any)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(line)
        column.addWidget(self.table, 1)
        self.search.textChanged.connect(self._look_for)
        self.any.clicked.connect(self.choose_any)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self.chosen.emit(self.track_id))
        self.table.doubleClicked.connect(lambda _index: self.taken.emit(self.track_id))         # (`activated` is a single click on some desktops)

    @property
    def track_id(self) -> int:
        """The song that is chosen, or -1."""
        rows = self.table.selectionModel().selectedRows()
        return self.model.songs[self.found.mapToSource(rows[0]).row()].track_id if rows else -1

    def _look_for(self, text: str) -> None:
        now = self.track_id
        self.found.look_for(text)
        if self.track_id != now:                                # (a table chooses the next one when a chosen one goes)
            self.table.clearSelection()

    def show_songs(self, songs: list[LikeSong]) -> None:
        self.model.show_songs(songs)
        self.any.setEnabled(bool(songs))

    def choose(self, track_id: int) -> bool:
        """This song, if it is there."""
        row = next((row for row, song in enumerate(self.model.songs) if song.track_id == track_id), None)
        if row is None:
            return False
        index = self.found.mapFromSource(self.model.index(row, SONG))
        if not index.isValid():                                 # (the search hides it)
            self.search.clear()
            index = self.found.mapFromSource(self.model.index(row, SONG))
        self.table.selectRow(index.row())
        self.table.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
        return True

    def choose_any(self) -> None:
        """One of those that can be followed well, but not the one that is chosen."""
        best = sorted((song for song in self.model.songs if not math.isnan(song.well)), key=lambda song: -song.well)
        good = [song.track_id for k, song in enumerate(best) if (song.well >= GOOD or k < AT_LEAST) and song.track_id != self.track_id]
        if good:
            self.choose(random.choice(good))
