"""The songs of the collection as a tree with columns, for the Library window: boxes to tick, how much of each group is in the
library, its length, and what has been worked out about it."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from PySide6.QtCore import QAbstractItemModel, QModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from ..collection import WORK, Count, Draft, Row
from .library_panel import TRACK_ID, SongTreeView, _details

NAME, LIBRARY, LENGTH, NEW = "name", "library", "length", "new"
COLUMNS = (NAME, LIBRARY, LENGTH, *WORK, NEW)           # (the last only in the view by folder)
TITLES = {NAME: "", LIBRARY: "In the library", LENGTH: "Length", **WORK, NEW: "New files"}
TIPS = {LIBRARY: "How many of these songs are in the library. +3: three would be added, −2: two would be set aside, once you apply "
                 "your ticks.",
        **{w: f"How many of the library's songs {has}: a full circle is all of them, an empty one none."
           for w, has in zip(WORK, ("have been analysed", "have had their chords heard", "have been separated into parts"))},
        NEW: "Folders whose tick you set: files that come to them later join the library automatically."}
WIDTHS = {LIBRARY: 150, LENGTH: 84, **dict.fromkeys(WORK, 78), NEW: 150}
JOINS = "join in automatically"
COLUMN, COUNT, STATUS = (Qt.ItemDataRole.UserRole + 20 + i for i in range(3))
WITHOUT = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
WITH_BOX = WITHOUT | Qt.ItemFlag.ItemIsUserCheckable
CIRCLE = 11
# What is about to change, and how much is done: on a light background, on a dark one.
ADDED, ASIDE, DONE = ("#1a7f37", "#3fb950"), ("#b3541e", "#f0883e"), ("#2a78d6", "#58a6ff")


def length_text(seconds: float) -> str:
    """"3:42", "45 min", "3 h 05 min"."""
    seconds = round(seconds)
    if seconds < 600:
        return f"{seconds // 60}:{seconds % 60:02d}" if seconds else ""
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 90 else f"{minutes // 60:,} h {minutes % 60:02d} min"


def percent(share: float) -> int:
    """Never all or nothing when it is not."""
    return min(max(round(100 * share), 1), 99) if 0 < share < 1 else round(100 * share)


class CollectionModel(QAbstractItemModel):
    """`rows` (`collection.rows`) with what `draft` says of them."""

    looksChanged = Signal()         # any row may look different (`dataChanged` would have to go through all the groups)

    def __init__(self, draft: Draft, parent=None):
        super().__init__(parent)
        self.draft = draft
        self.rows: list[Row] = []
        self.columns = COLUMNS
        self.playing = -1
        self._counts: dict[Row, Count] = {}         # what was asked for since something changed

    def set_rows(self, rows: list[Row], folders: bool) -> None:
        """`folders`: they are folders, which say what a new file in them gets."""
        self.beginResetModel()
        self.rows, self.columns = rows, COLUMNS if folders else COLUMNS[:-1]
        self._counts.clear()
        self.endResetModel()

    def refresh(self) -> None:
        """The ticks have changed, not the rows."""
        self._counts.clear()
        self.looksChanged.emit()

    def set_playing(self, song: int) -> None:
        if song != self.playing:
            self.playing = song
            self.looksChanged.emit()

    def groups(self, rows: Sequence[Row] | None = None) -> Iterator[QModelIndex]:
        """Every group, those around others first."""
        for row in self.rows if rows is None else rows:
            if row.rows:
                yield self.createIndex(row.at, 0, row)
                yield from self.groups(row.rows)

    def count(self, row: Row) -> Count:
        if row not in self._counts:
            self._counts[row] = self.draft.count(row.songs)
        return self._counts[row]

    # --- the tree ---

    @staticmethod
    def row(index: QModelIndex) -> Row:
        return index.internalPointer()

    def index(self, at: int, column: int, around: QModelIndex = QModelIndex()) -> QModelIndex:
        rows = self.row(around).rows if around.isValid() else self.rows
        return self.createIndex(at, column, rows[at]) if 0 <= at < len(rows) and 0 <= column < len(self.columns) else QModelIndex()

    def parent(self, index: QModelIndex) -> QModelIndex:
        around = self.row(index).around if index.isValid() else None
        return self.createIndex(around.at, 0, around) if around is not None else QModelIndex()

    def rowCount(self, around: QModelIndex = QModelIndex()) -> int:  # noqa: N802 - Qt API
        return len(self.row(around).rows if around.isValid() else self.rows)

    def columnCount(self, _around: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return len(self.columns)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        return WITH_BOX if index.column() == 0 else WITHOUT

    def headerData(self, section: int, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return TITLES[self.columns[section]]
            if role == Qt.ItemDataRole.ToolTipRole:
                return TIPS.get(self.columns[section])
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return Qt.AlignmentFlag.AlignCenter if self.columns[section] in WORK else self._alignment(self.columns[section])
        return None

    @staticmethod
    def _alignment(column: str) -> Qt.AlignmentFlag:
        side = Qt.AlignmentFlag.AlignRight if column == LENGTH else Qt.AlignmentFlag.AlignLeft
        return side | Qt.AlignmentFlag.AlignVCenter

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, column = self.row(index), self.columns[index.column()]
        if role == TRACK_ID:
            return -1 if row.song is None else row.song
        if role == COLUMN:
            return column
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return self._alignment(column)
        if role == Qt.ItemDataRole.DisplayRole:
            return self._text(row, column)
        if role == Qt.ItemDataRole.ToolTipRole:
            return self._tip(row, column)
        if role == COUNT:
            return self.count(row)
        if role == STATUS:
            return self.status(row)
        if role == Qt.ItemDataRole.CheckStateRole and column == NAME:
            return self.ticked(row)
        if role == Qt.ItemDataRole.FontRole and row.song is not None and row.song == self.playing:
            font = QFont()
            font.setBold(True)
            return font
        return None

    # --- what a row says ---

    def ticked(self, row: Row) -> Qt.CheckState:
        c = self.count(row)
        if not c.songs:                         # a folder without songs yet
            return Qt.CheckState.Checked if row.folder and self.draft.joins(row.folder) else Qt.CheckState.Unchecked
        return (Qt.CheckState.Checked if c.inside == c.songs else Qt.CheckState.PartiallyChecked if c.inside
                else Qt.CheckState.Unchecked)

    def _text(self, row: Row, column: str) -> str:
        if column == NAME:
            return ("▶ " if row.song is not None and row.song == self.playing else "") + row.name
        if column == LENGTH:
            return length_text(self.count(row).seconds)
        if column == NEW and row.folder and self.draft.joins(row.folder):
            return JOINS
        if column == LIBRARY and row.song is None:
            c = self.count(row)
            return f"{c.songs:,}" if c.inside == c.songs else f"{f'{c.inside:,}' if c.inside else '–'} of {c.songs:,}"
        if column in WORK and row.song is None and (share := self.count(row).done[column]) is not None and 0 < share < 1:
            return f"{percent(share)} %"
        return ""

    def status(self, row: Row) -> str:
        """Of a song: what is about to happen to it, or that it is not as usual."""
        if row.song is None:
            return ""
        c, collection = self.count(row), self.draft.collection
        if c.added:
            return "to add"
        if c.aside:
            return "to set aside"
        if not collection.songs[row.song].found:
            return "not found"
        return "set aside" if not c.inside and row.song in collection.worked else ""

    def _tip(self, row: Row, column: str) -> str:
        if row.song is not None:
            track = self.draft.collection.songs[row.song]
            return _details(track.label, track)
        if column in WORK and (share := self.count(row).done[column]) is not None:
            ours = self.count(row).inside - self.count(row).added + self.count(row).aside
            return f"{round(share * ours):,} of the {ours:,} in the library"
        return row.folder or row.name


class CollectionDelegate(QStyledItemDelegate):
    """Draws the circles, and what is about to change."""

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt API
        super().initStyleOption(option, index)
        if index.data(COLUMN) in WORK:
            option.text = ""                            # (the percentage goes beside the circle)
        elif index.data(STATUS) == "not found":
            option.palette.setBrush(QPalette.ColorRole.Text, option.palette.brush(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        size = super().sizeHint(option, index)
        return QSize(size.width(), max(size.height(), 22))

    def paint(self, p: QPainter, option, index: QModelIndex) -> None:
        super().paint(p, option, index)
        column, dark = index.data(COLUMN), option.palette.color(QPalette.ColorRole.Base).lightness() < 128
        if column == NAME and dark:
            self._box(p, option, index)
        if column != LIBRARY and column not in WORK:
            return
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        ink = option.palette.color(QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text)

        def color(pair: tuple[str, str]) -> QColor:
            return ink if selected else QColor(pair[dark])

        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setClipRect(option.rect)
        if column == LIBRARY:
            self._changes(p, option, index, color, ink)
        elif (share := index.data(COUNT).done[column]) is not None:
            self._circle(p, option.rect, share, index.data(), color(DONE), ink)
        p.restore()

    def _box(self, p: QPainter, option, index: QModelIndex) -> None:
        """An outline for the box to tick, which the style draws in the colour of a dark background."""
        whole = QStyleOptionViewItem(option)
        self.initStyleOption(whole, index)
        box = option.widget.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, whole, option.widget)
        color = option.palette.color(QPalette.ColorRole.Text)
        color.setAlpha(110)
        p.save()
        p.setPen(color)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(box.adjusted(0, 0, -1, -1))
        p.restore()

    @staticmethod
    def _circle(p: QPainter, rect, share: float, text: str, color: QColor, ink: QColor) -> None:
        circle = QRectF(rect.left() + 13.5, rect.center().y() + 0.5 - CIRCLE / 2, CIRCLE, CIRCLE)
        ring = QColor(color)
        ring.setAlpha(255 if share else 120)
        p.setPen(QPen(ring, 1.2))
        p.setBrush(color if share == 1 else Qt.BrushStyle.NoBrush)
        p.drawEllipse(circle)
        if 0 < share < 1:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawPie(circle, 90 * 16, -round(percent(share) / 100 * 360 * 16))
            p.setPen(ink)
            p.drawText(QPointF(circle.right() + 6, rect.center().y() + p.fontMetrics().ascent() / 2 - 0.5), text)

    @staticmethod
    def _changes(p: QPainter, option, index: QModelIndex, color, ink: QColor) -> None:
        count, status, text = index.data(COUNT), index.data(STATUS), index.data() or ""
        x = option.rect.left() + 4 + (option.fontMetrics.horizontalAdvance(text) + 10 if text else 0)
        said = [(status, {"to add": ADDED, "to set aside": ASIDE}.get(status))] if index.data(TRACK_ID) >= 0 else \
            [(f"+{count.added:,}" if count.added else "", ADDED), (f"−{count.aside:,}" if count.aside else "", ASIDE)]
        for what, pair in said:
            if what:
                faint = QColor(ink)
                faint.setAlpha(150)
                p.setPen(color(pair) if pair else faint)
                p.drawText(QRectF(x, option.rect.top(), 300, option.rect.height()), Qt.AlignmentFlag.AlignVCenter, what)
                x += option.fontMetrics.horizontalAdvance(what) + 8


class CollectionView(SongTreeView):
    """The tree itself. A box that is clicked in a selected row is meant for all the selected rows."""

    ticked = Signal(list, bool)         # rows, and whether they get a tick or lose theirs

    def __init__(self, model: CollectionModel, parent=None):
        super().__init__(parent)
        self.nothing = ""               # what is said when there is no row
        self.setModel(model)
        self.setItemDelegate(CollectionDelegate(self))
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setAllColumnsShowFocus(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.header().setStretchLastSection(False)
        self.header().setSectionsMovable(False)
        model.modelReset.connect(self._size_columns)
        model.looksChanged.connect(self.viewport().update)
        self._size_columns()
        self.checkToggled.connect(self._toggle)
        self.checkDoubleClicked.connect(self._toggle)       # (the first click of two has toggled it already)

    def _size_columns(self) -> None:
        for i, column in enumerate(self.model().columns):
            self.header().setSectionResizeMode(i, QHeaderView.ResizeMode.Interactive if column in WIDTHS else QHeaderView.ResizeMode.Stretch)
            if column in WIDTHS:
                self.header().resizeSection(i, WIDTHS[column])

    def selected_rows(self) -> list[Row]:
        return [self.model().row(i) for i in self.selectionModel().selectedRows()]

    def _toggle(self, index: QModelIndex) -> None:
        model = self.model()
        row, on = model.row(index), index.siblingAtColumn(0).data(Qt.ItemDataRole.CheckStateRole) != Qt.CheckState.Checked
        rows = self.selected_rows()
        self.ticked.emit(rows if row in rows else [row], on)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Space plays, as everywhere. (Enter ticks: `SongTreeView`.)"""
        if event.key() == Qt.Key.Key_Space and self.currentIndex().isValid():
            self.playRequested.emit(self.currentIndex())
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self.nothing and not self.model().rowCount():
            p = QPainter(self.viewport())
            p.setPen(self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))
            p.drawText(self.viewport().rect().adjusted(20, 20, -20, -20),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.nothing)

    # --- which groups are open ---

    def open_keys(self) -> set[str]:
        return {self.model().row(i).key for i in self.model().groups() if self.isExpanded(i)}

    def open_these(self, keys: set[str]) -> None:
        for index in self.model().groups():
            if self.model().row(index).key in keys:
                self.setExpanded(index, True)

    def show_row(self, key: str) -> None:
        """Make the group with this key the current one, in sight."""
        for index in self.model().groups():
            if self.model().row(index).key == key:
                self.setCurrentIndex(index)
                self.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtTop)
                return


__all__ = ["CollectionModel", "CollectionView", "length_text"]
