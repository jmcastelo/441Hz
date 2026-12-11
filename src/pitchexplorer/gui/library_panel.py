"""The songs of the current selection: checkboxes choose which are drawn and compared, a click on a
name focuses one song (the Song and Timelines panels show it, Play plays it).

- Click a name: focus that song. Double-click a name: play it.
- Click a checkbox: show or hide that song. Double-click a checkbox: only that song checked, or, if
  it already was the only one, every song the search leaves visible.
- Keys: Up/Down move the focus, Enter checks or unchecks the focused song (Space is play/pause).
- Right-click: put songs on the Audition decks.
"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QLabel, QLineEdit, QListView, QMenu, QMessageBox,
                               QPushButton, QStyle, QStyleOptionViewItem, QVBoxLayout, QWidget)

from ..audition import MAX_DECKS, DeckSpec, typical_moment
from .state import AppState

TRACK_ID = Qt.ItemDataRole.UserRole + 1


def _details(label: str, track) -> str:
    """A song's tooltip, which the search also filters on: artist – title, album (year), file path,
    and which of these were guessed from the path."""
    if track is None:
        return label
    album = (track.album or "") + (f" ({track.year})" if track.year else "")
    guessed = track.guessed_fields
    note = ("From the file's folders and name (no tag): " + ", ".join(
        {"tracknumber": "track number"}.get(f, f) for f in guessed)) if guessed else ""
    return "\n".join(x for x in (label, album.strip(), track.path, note) if x)
MANY = 300    # checking more songs than this at once asks first (the 3D view slows down)


class SongListView(QListView):
    """A list whose checkboxes are handled apart from the rows: clicking a checkbox does not move the
    focus, and double-clicking one is reported instead of toggling it twice."""

    checkToggled = Signal(QModelIndex)
    checkDoubleClicked = Signal(QModelIndex)
    playRequested = Signal(QModelIndex)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._press: QModelIndex | None = None
        self._after_double = False

    def on_checkbox(self, pos) -> QModelIndex | None:
        index = self.indexAt(pos)
        if not index.isValid():
            return None
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        option.rect = self.visualRect(index)
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        rect = self.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self)
        return index if rect.adjusted(-2, -2, 2, 2).contains(pos) else None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        index = self.on_checkbox(event.position().toPoint())
        if index is not None and event.button() == Qt.MouseButton.LeftButton:
            self._press = index
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._after_double:                      # the release that ends a double-click
            self._after_double = False
            self._press = None
            event.accept()
            return
        if self._press is not None:
            index = self.on_checkbox(event.position().toPoint())
            if index is not None and index == self._press:
                self.checkToggled.emit(index)
            self._press = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        index = self.on_checkbox(event.position().toPoint())
        if index is not None:
            self._after_double = True
            self.checkDoubleClicked.emit(index)
            event.accept()
            return
        index = self.indexAt(event.position().toPoint())
        if index.isValid():
            self.playRequested.emit(index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentIndex().isValid():
            self.checkToggled.emit(self.currentIndex())
            event.accept()
            return
        super().keyPressEvent(event)


class LibraryPanel(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._items: dict[int, QStandardItem] = {}
        self._updating = False

        self.search = QLineEdit(placeholderText="Search title, artist, album…")
        self.search.setClearButtonEnabled(True)

        self.model = QStandardItemModel(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy.setFilterRole(Qt.ItemDataRole.ToolTipRole)  # the tooltip: see _details

        self.view = SongListView()
        self.view.setModel(self.proxy)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setUniformItemSizes(True)

        self.count = QLabel()
        every = QPushButton("All")
        every.setToolTip("Check every song the search leaves visible")
        every.clicked.connect(lambda: self._check_visible())
        none = QPushButton("None")
        none.setToolTip("Uncheck every song")
        none.clicked.connect(lambda: self.state.set_shown([]))

        bottom = QHBoxLayout()
        bottom.addWidget(self.count, 1)
        bottom.addWidget(every)
        bottom.addWidget(none)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.search)
        layout.addWidget(self.view, 1)
        layout.addLayout(bottom)
        hint = QLabel("Check to draw and compare · click a name to focus · double-click to play")
        hint.setStyleSheet("color: gray;")
        hint.setWordWrap(True)
        hint.setToolTip("Double-click a checkbox: only that song, or (if no other song was checked) all "
                        "songs the search leaves visible.\nEnter checks or unchecks the focused song; "
                        "Space plays or pauses it.")
        layout.addWidget(hint)

        self.search.textChanged.connect(self.proxy.setFilterFixedString)
        self.search.textChanged.connect(self._update_count)
        self.view.selectionModel().currentChanged.connect(self._on_current)
        self.view.checkToggled.connect(self._toggle)
        self.view.checkDoubleClicked.connect(self._solo_or_all)
        self.view.playRequested.connect(self._play)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._menu)
        state.embeddingChanged.connect(self._populate)
        state.shownChanged.connect(self._sync_checks)
        state.focusChanged.connect(self._sync_focus)
        state.currentTrackChanged.connect(self._mark_playing)

    # --- contents ---------------------------------------------------------------------

    def _populate(self, emb) -> None:
        self._updating = True
        self.model.clear()
        self._items.clear()
        tracks = self.state.project.tracks()
        entries = sorted(((tracks[int(t)].label if int(t) in tracks else f"#{t}", int(t))
                          for t in emb.track_ids), key=lambda e: e[0].lower())
        for label, tid in entries:
            item = QStandardItem(label)
            item.setData(tid, TRACK_ID)
            item.setCheckable(True)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setToolTip(_details(label, tracks.get(tid)))
            self.model.appendRow(item)
            self._items[tid] = item
        self._updating = False
        self._sync_checks(self.state.shown)
        self._sync_focus(self.state.focus)
        self._mark_playing(self.state.current_track)

    def _tid(self, index: QModelIndex) -> int:
        return int(self.proxy.data(index, TRACK_ID))

    def _visible(self) -> list[int]:
        return [self._tid(self.proxy.index(r, 0)) for r in range(self.proxy.rowCount())]

    def _update_count(self) -> None:
        visible, total = self.proxy.rowCount(), self.model.rowCount()
        checked = len(self.state.shown)
        text = f"{visible} of {total} songs" if visible != total else f"{total} songs"
        self.count.setText(f"{checked} checked · {text}" if checked else text)

    # --- checking ---------------------------------------------------------------------

    def _toggle(self, index: QModelIndex) -> None:
        tid = self._tid(index)
        shown = list(self.state.shown)
        self.state.set_shown([t for t in shown if t != tid] if tid in shown else shown + [tid])

    def _solo_or_all(self, index: QModelIndex) -> None:
        """Only this song; or, if no other song was checked, every visible song."""
        tid = self._tid(index)
        if [t for t in self.state.shown if t != tid]:
            self.state.set_shown([tid])
            return
        self._check_visible(first=tid)

    def _check_visible(self, first: int = -1) -> None:
        """Check every song the search leaves visible (`first` leads the list: it gets the first colour).
        Asks first above MANY songs."""
        visible = self._visible()
        if len(visible) > MANY and QMessageBox.question(
                self, "Check all", f"Check all {len(visible)} songs? Drawing that many trajectories "
                "slows the 3D view down.\n(Type in the search box to narrow the list first.)") \
                != QMessageBox.StandardButton.Yes:
            return
        self.state.set_shown(([first] if first >= 0 else []) + [t for t in visible if t != first])

    def _play(self, index: QModelIndex) -> None:
        tid = self._tid(index)
        self.state.set_focus(tid)
        self.state.request_seek(tid, 0.0)

    def _menu(self, pos) -> None:
        index = self.view.indexAt(pos)
        menu = QMenu(self)
        if index.isValid():
            tid = self._tid(index)
            playing = tid == self.state.current_track
            menu.addAction("Send to a deck" + (" (where it plays)" if playing else ""),
                           lambda: self.state.send_to_decks([DeckSpec(tid, self._cue(tid))]))
        checked = [t for t in self.state.shown if t in self._items][:MAX_DECKS]
        act = menu.addAction(f"Send the checked songs to the decks ({len(checked)})",
                             lambda: self.state.send_to_decks([DeckSpec(t, self._cue(t)) for t in checked],
                                                              replace=True))
        act.setEnabled(bool(checked))
        act.setToolTip(f"Replaces the decks; at most {MAX_DECKS} songs")
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def _cue(self, tid: int) -> float:
        """Where a song sent to a deck starts: where it plays, else its most typical moment."""
        if tid == self.state.current_track:
            return self.state.position
        emb = self.state.embedding
        return typical_moment(emb, tid) if emb is not None and tid in emb else 0.0

    def _sync_checks(self, ids: list[int]) -> None:
        """Checkboxes and colour marks follow AppState.shown (changed here or by another panel)."""
        checked = set(ids)
        self._updating = True
        for tid, item in self._items.items():
            on = tid in checked
            state = Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
            if item.checkState() != state:
                item.setCheckState(state)
            if on:
                pix = QPixmap(12, 12)
                pix.fill(self.state.color(tid))
                item.setIcon(QIcon(pix))
            elif not item.icon().isNull():
                item.setIcon(QIcon())
        self._updating = False
        self._update_count()

    # --- focus ------------------------------------------------------------------------

    def _on_current(self, current: QModelIndex, _previous) -> None:
        if not self._updating and current.isValid():
            self.state.set_focus(self._tid(current))

    def _sync_focus(self, tid: int) -> None:
        item = self._items.get(tid)
        if item is None:
            return
        index = self.proxy.mapFromSource(item.index())
        if index.isValid() and index != self.view.currentIndex():
            self._updating = True
            self.view.setCurrentIndex(index)
            self.view.scrollTo(index)
            self._updating = False

    def _mark_playing(self, tid: int) -> None:
        for t, item in self._items.items():
            font = item.font()
            if font.bold() != (t == tid):
                font.setBold(t == tid)
                item.setFont(font)
