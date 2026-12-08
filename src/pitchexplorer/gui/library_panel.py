"""Searchable list of the tracks in the current embedding.

Selecting tracks shows their trajectories; double-clicking plays one.
"""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, QSortFilterProxyModel, Qt
from PySide6.QtGui import QIcon, QPixmap, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QLabel, QLineEdit, QListView, QPushButton,
                               QVBoxLayout, QWidget)

from .state import AppState

TRACK_ID = Qt.ItemDataRole.UserRole + 1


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
        self.proxy.setFilterRole(Qt.ItemDataRole.ToolTipRole)  # tooltip holds label + path

        self.view = QListView()
        self.view.setModel(self.proxy)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.view.setUniformItemSizes(True)

        self.count = QLabel()
        clear = QPushButton("Clear selection")
        clear.clicked.connect(self.view.clearSelection)

        bottom = QHBoxLayout()
        bottom.addWidget(self.count, 1)
        bottom.addWidget(clear)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.search)
        layout.addWidget(self.view, 1)
        layout.addLayout(bottom)
        hint = QLabel("Select to show trajectories · double-click to play")
        hint.setStyleSheet("color: gray;")
        layout.addWidget(hint)

        self.search.textChanged.connect(self.proxy.setFilterFixedString)
        self.search.textChanged.connect(self._update_count)
        self.view.selectionModel().selectionChanged.connect(self._on_selection)
        self.view.doubleClicked.connect(self._on_double_click)
        state.embeddingChanged.connect(self._populate)
        state.selectionChanged.connect(self._sync_selection)
        state.currentTrackChanged.connect(self._mark_current)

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
            path = tracks[tid].path if tid in tracks else ""
            item.setToolTip(f"{label}\n{path}")
            self.model.appendRow(item)
            self._items[tid] = item
        self._updating = False
        self._update_count()

    def _update_count(self) -> None:
        shown, total = self.proxy.rowCount(), self.model.rowCount()
        self.count.setText(f"{shown} of {total} tracks" if shown != total else f"{total} tracks")

    def _on_selection(self, *_):
        if self._updating:
            return
        ids = [self.proxy.data(i, TRACK_ID) for i in self.view.selectionModel().selectedIndexes()]
        self.state.set_selection(ids)
        self._update_icons(ids)

    def _sync_selection(self, ids: list[int]) -> None:
        """Reflect selection changes made elsewhere (e.g. embedding reload)."""
        self._update_icons(ids)

    def _update_icons(self, ids) -> None:
        selected = set(ids)
        for tid, item in self._items.items():
            if tid in selected:
                pix = QPixmap(12, 12)
                pix.fill(self.state.color(tid))
                item.setIcon(QIcon(pix))
            elif not item.icon().isNull():
                item.setIcon(QIcon())

    def _on_double_click(self, index) -> None:
        tid = self.proxy.data(index, TRACK_ID)
        # Make sure the played track is shown.
        if tid not in self.state.selection:
            src = self.proxy.mapFromSource(self._items[tid].index())
            self.view.selectionModel().select(src, QItemSelectionModel.SelectionFlag.Select)
        self.state.request_seek(tid, 0.0)

    def _mark_current(self, tid: int) -> None:
        for t, item in self._items.items():
            font = item.font()
            font.setBold(t == tid)
            item.setFont(font)
