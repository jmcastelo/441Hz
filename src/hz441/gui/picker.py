"""A drop-down for long lists: it looks like any other, but opens a search field over its entries,
grouped in a tree, instead of one long list.

- Entries are added with `add(text, data, path, label)`: `path` names the groups an entry sits in
  (e.g. ("The Who", "Who's Next")), `label` how the tree shows it (the closed drop-down shows
  `text`). Entries keep their place in the drop-down's own list, so `currentData`, `findData` and
  `currentIndexChanged` work as for any QComboBox.
- `set_shortcuts(fn)`: groups shown first, open, worked out each time the list opens (e.g. the
  checked songs): `fn()` returns [(group name, [data of its entries]), ...].
- Typing filters as you type, on the entry and the names of its groups ("doolittle" finds the
  album's songs), every word in any order ("who baba"); groups with matches open. ↑/↓ move, Enter picks, Esc closes. A click on a group
  opens or closes it. When the list opens, the current entry's group is open and the entry chosen.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from PySide6.QtCore import QEvent, QModelIndex, QPoint, QRegularExpression, QSize, QSortFilterProxyModel, Qt
from PySide6.QtGui import QFont, QGuiApplication, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QFrame, QLineEdit, QTreeView, QVBoxLayout

PATH = Qt.ItemDataRole.UserRole + 40     # on an entry: the groups it sits in (a tuple of names)
LABEL = Qt.ItemDataRole.UserRole + 41    # on an entry: how the tree shows it (default: its text)
ROW = Qt.ItemDataRole.UserRole + 42      # in the tree: the entry's row in the drop-down (None on a group)
SEARCH = Qt.ItemDataRole.UserRole + 43   # in the tree: the text the search looks in

MAX_WIDTH = 640
MAX_HEIGHT = 520


class PickerCombo(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._shortcuts: Callable[[], list[tuple[str, list]]] | None = None
        self._popup: _Popup | None = None

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        # As wide as its longest entry when there is room, but it may shrink (cutting the entry
        # shown; the list that opens shows them whole) rather than widen a panel past its room.
        hint = super().minimumSizeHint()
        least = 14 * self.fontMetrics().averageCharWidth() + 30
        return QSize(min(hint.width(), least), hint.height())

    def add(self, text: str, data=None, path: Sequence[str] = (), label: str | None = None,
            enabled: bool = True) -> None:
        self.addItem(text, data)
        row = self.count() - 1
        self.setItemData(row, tuple(path), PATH)
        if label is not None:
            self.setItemData(row, label, LABEL)
        if not enabled:
            self.model().item(row).setEnabled(False)

    def set_shortcuts(self, fn: Callable[[], list[tuple[str, list]]] | None) -> None:
        self._shortcuts = fn

    def showPopup(self) -> None:  # noqa: N802 - Qt API
        if self.count() == 0 or not self.isEnabled():
            return
        self._popup = _Popup(self)
        self._popup.open_below()

    def hidePopup(self) -> None:  # noqa: N802
        if self._popup is not None:
            self._popup.close()
        super().hidePopup()

    def _picked(self, row: int) -> None:
        """An entry chosen in the list, as a click in an ordinary drop-down would."""
        changed = row != self.currentIndex()
        self.setCurrentIndex(row)
        self.activated.emit(row)
        if not changed:
            self.update()


class _Popup(QFrame):
    def __init__(self, box: PickerCombo):
        super().__init__(box, Qt.WindowType.Popup)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)   # a click on the box closes, not reopens
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.search = QLineEdit(placeholderText="Type to search…")
        self.search.setClearButtonEnabled(True)
        self.model = QStandardItemModel(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterRole(SEARCH)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy.setRecursiveFilteringEnabled(True)
        self.proxy.setAutoAcceptChildRows(True)
        self.view = QTreeView()
        self.view.setModel(self.proxy)
        self.view.setHeaderHidden(True)
        self.view.setUniformRowHeights(True)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setExpandsOnDoubleClick(False)
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)          # typing stays in the search field
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        layout.addWidget(self.search)
        layout.addWidget(self.view)
        self._open: list[QStandardItem] = []
        self._current: QStandardItem | None = None
        self._build()
        self.search.textChanged.connect(self._filter)
        self.view.clicked.connect(self._clicked)
        self.search.installEventFilter(self)
        self._restore_view()

    @property
    def box(self) -> PickerCombo:
        """The box it belongs to. Not kept: it is deleted a moment after it closes, and if it then let go of the last reference to
        its box, the box would delete it a second time (a crash)."""
        return self.parent()

    # --- contents -------------------------------------------------------------------------------

    def _build(self) -> None:
        box, root = self.box, self.model.invisibleRootItem()
        bold = QFont()
        bold.setBold(True)
        groups: dict[tuple, QStandardItem] = {}
        current = box.currentIndex()

        def leaf(row: int, full: bool = False) -> QStandardItem:
            """`full`: shown by its text, out of its groups (which its label relies on)."""
            label = box.itemText(row) if full else box.itemData(row, LABEL) or box.itemText(row)
            item = QStandardItem(box.itemIcon(row), label)
            item.setData(row, ROW)
            path = box.itemData(row, PATH) or ()
            item.setData(" ".join((box.itemText(row), label, *path)), SEARCH)
            item.setEnabled(bool(box.model().flags(box.model().index(row, 0)) & Qt.ItemFlag.ItemIsEnabled))
            item.setToolTip(box.itemData(row, Qt.ItemDataRole.ToolTipRole) or "")
            return item

        def group(name: str, parent: QStandardItem) -> QStandardItem:
            item = QStandardItem(name)
            item.setData(None, ROW)
            item.setData(name, SEARCH)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            parent.appendRow(item)
            return item

        for name, values in (box._shortcuts() if box._shortcuts is not None else []):
            rows = [r for r in (box.findData(v) for v in values) if r >= 0]
            if rows:
                g = group(name, root)
                g.setFont(bold)
                for r in rows:
                    g.appendRow(leaf(r, full=True))
                self._open.append(g)
        for row in range(box.count()):
            if box.itemData(row, Qt.ItemDataRole.AccessibleDescriptionRole) == "separator":
                continue
            path = tuple(box.itemData(row, PATH) or ())
            parent = root
            for depth in range(len(path)):
                key = path[:depth + 1]
                if key not in groups:
                    groups[key] = group(path[depth], parent)
                parent = groups[key]
            item = leaf(row)
            parent.appendRow(item)
            if row == current:
                self._current = item
        for g in groups.values():                     # counts, once filled
            n = self._count(g)
            g.setText(f"{g.text()}  ({n})")

    @staticmethod
    def _count(item: QStandardItem) -> int:
        return sum(_Popup._count(item.child(r)) if item.child(r).data(ROW) is None else 1
                   for r in range(item.rowCount()))

    def _restore_view(self) -> None:
        """Groups closed but the shortcuts and the current entry's; the current entry chosen."""
        self.view.collapseAll()
        for g in self._open:
            self.view.expand(self.proxy.mapFromSource(g.index()))
        if self._current is not None:
            index = self.proxy.mapFromSource(self._current.index())
            parent = index.parent()
            while parent.isValid():
                self.view.expand(parent)
                parent = parent.parent()
            self.view.setCurrentIndex(index)
            self.view.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)

    def _filter(self, text: str) -> None:
        """Entries holding every word typed, in any order ("who baba" finds "The Who – Baba O'Riley")."""
        words = text.split()
        self.proxy.setFilterRegularExpression(QRegularExpression(
            "".join(f"(?=.*{re.escape(w)})" for w in words),
            QRegularExpression.PatternOption.CaseInsensitiveOption))
        if not text:
            self._restore_view()
            return
        self.view.expandAll()
        first = self._next_leaf(QModelIndex(), 1)
        if first.isValid():
            self.view.setCurrentIndex(first)
            self.view.scrollTo(first)

    # --- choosing --------------------------------------------------------------------------------

    def _clicked(self, index: QModelIndex) -> None:
        if index.data(ROW) is None:
            self.view.setExpanded(index, not self.view.isExpanded(index))
        elif index.flags() & Qt.ItemFlag.ItemIsEnabled:
            self._pick(index)

    def _pick(self, index: QModelIndex) -> None:
        row = index.data(ROW)
        box = self.box
        self.close()
        if row is not None:
            box._picked(int(row))

    def _visible_leaves(self) -> list[QModelIndex]:
        """The entries that can be chosen and are shown (in open groups), top to bottom."""
        out: list[QModelIndex] = []

        def walk(parent: QModelIndex) -> None:
            for r in range(self.proxy.rowCount(parent)):
                i = self.proxy.index(r, 0, parent)
                if i.data(ROW) is None:
                    if self.view.isExpanded(i):
                        walk(i)
                elif i.flags() & Qt.ItemFlag.ItemIsEnabled:
                    out.append(i)
        walk(QModelIndex())
        return out

    def _next_leaf(self, index: QModelIndex, step: int) -> QModelIndex:
        leaves = self._visible_leaves()
        if not leaves:
            return QModelIndex()
        if not index.isValid() or index not in leaves:
            return leaves[0] if step > 0 else leaves[-1]
        i = leaves.index(index) + step
        return leaves[max(0, min(i, len(leaves) - 1))]

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if obj is self.search and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
                page = max(1, self.view.viewport().height() // max(1, self.view.sizeHintForRow(0)) - 1)
                step = {Qt.Key.Key_Down: 1, Qt.Key.Key_Up: -1, Qt.Key.Key_PageDown: page,
                        Qt.Key.Key_PageUp: -page}[key]
                index = self._next_leaf(self.view.currentIndex(), step)
                if index.isValid():
                    self.view.setCurrentIndex(index)
                    self.view.scrollTo(index)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                index = self.view.currentIndex()
                if index.isValid() and index.data(ROW) is not None:
                    self._pick(index)
                return True
            if key == Qt.Key.Key_Escape:
                self.close()
                return True
        return False

    # --- placing -----------------------------------------------------------------------------------

    def open_below(self) -> None:
        box = self.box
        self.view.resizeColumnToContents(0)
        rows = sum(1 for _ in self._all_rows())
        row_h = max(16, self.view.sizeHintForRow(0) if self.proxy.rowCount() else 20)
        width = max(box.width(), min(MAX_WIDTH, self.view.sizeHintForColumn(0) + 48))
        height = min(MAX_HEIGHT, self.search.sizeHint().height() + row_h * min(rows, 24) + 16)
        below = box.mapToGlobal(QPoint(0, box.height()))
        screen = QGuiApplication.screenAt(below) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        x = max(area.left(), min(below.x(), area.right() - width))
        y = below.y() if below.y() + height <= area.bottom() else max(area.top(), box.mapToGlobal(QPoint(0, 0)).y() - height)
        self.setGeometry(x, y, width, height)
        self.show()
        self.search.setFocus()

    def _all_rows(self):
        stack = [QModelIndex()]
        while stack:
            parent = stack.pop()
            for r in range(self.proxy.rowCount(parent)):
                i = self.proxy.index(r, 0, parent)
                yield i
                if self.view.isExpanded(i):
                    stack.append(i)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.box._popup is self:
            self.box._popup = None
        super().closeEvent(event)


def add_song_groups(box: PickerCombo, tracks: dict, track_ids, prefix: str = "") -> dict[str, list[int]]:
    """Each artist and each album of these songs as an entry ("Artist: …", "Album: …"), grouped
    under Artists and Albums (albums under their artist). Returns {entry data: song ids}."""
    artists: dict[str, list[int]] = {}
    albums: dict[tuple[str, str], list[int]] = {}
    for t in track_ids:
        tr = tracks.get(int(t))
        if tr is None:
            continue
        if tr.artist:
            artists.setdefault(tr.artist, []).append(int(t))
        if tr.album:
            albums.setdefault((tr.artist or "", tr.album), []).append(int(t))
    for a in sorted(artists, key=str.casefold):
        box.add(f"{prefix}Artist: {a} ({len(artists[a])})", "artist:" + a, ("Artists",), f"{a}  ({len(artists[a])})")
    for ar, al in sorted(albums, key=lambda k: (k[0].casefold(), k[1].casefold())):
        n = len(albums[ar, al])
        box.add(f"{prefix}Album: {al}" + (f" – {ar}" if ar else "") + f" ({n})", f"album:{ar}\x1f{al}",
                ("Albums", ar or "Unknown artist"), f"{al}  ({n})")
    groups = {"artist:" + a: ids for a, ids in artists.items()}
    groups.update({f"album:{ar}\x1f{al}": ids for (ar, al), ids in albums.items()})
    return groups

