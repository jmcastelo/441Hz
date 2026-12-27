"""The folders of the collection as a tree, to tick some of them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

PATH = Qt.ItemDataRole.UserRole
NOT_THERE = "no song of your music folders is in it"


class FolderTree(QTreeWidget):
    """`folders`: {path: (songs in it, those of them in the library)} (`Library.folders`). A tick takes a folder with all that is
    inside it, whose own ticks are then given and cannot be changed. A folder that is ticked and no longer in the collection is
    still listed, for its tick to be taken away."""

    changed = Signal()

    def __init__(self, folders: Mapping[str, tuple[int, int]], ticked: Iterable[str] = (), parent=None):
        super().__init__(parent)
        self.setColumnCount(2)
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        ticked = set(ticked)
        self._rows: dict[str, QTreeWidgetItem] = {}
        for path in sorted(folders):                                # (a folder comes before those inside it)
            around = next((self._rows[f] for f in map(str, Path(path).parents) if f in self._rows), None)
            total, ours = folders[path]
            row = self._row(path, Path(path).name if around is not None else path,
                            f"{ours:,}" if ours == total else f"{ours:,} of {total:,}")
            row.setToolTip(1, f"{path}: {total:,} song{'s' * (total != 1)}, {ours:,} in the library")
            self.addTopLevelItem(row) if around is None else around.addChild(row)
        for path in sorted(ticked - set(folders)):
            row = self._row(path, path, "–")
            row.setToolTip(0, NOT_THERE)
            self.addTopLevelItem(row)
        for path in sorted(ticked):
            self._tick(self._rows[path], True)
            around = self._rows[path].parent()
            while around is not None:                               # what is ticked is seen
                around.setExpanded(True)
                around = around.parent()
        if self.topLevelItemCount() == 1:
            self.topLevelItem(0).setExpanded(True)
        self.itemChanged.connect(self._on_item)

    def _row(self, path: str, name: str, songs: str) -> QTreeWidgetItem:
        row = QTreeWidgetItem([name, songs])
        row.setData(0, PATH, path)
        row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        row.setCheckState(0, Qt.CheckState.Unchecked)
        row.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._rows[path] = row
        return row

    def _tick(self, row: QTreeWidgetItem, on: bool) -> None:
        row.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        for i in range(row.childCount()):
            row.child(i).setDisabled(on)
            self._tick(row.child(i), on)

    def _on_item(self, row: QTreeWidgetItem, column: int) -> None:
        if column == 0:
            self.blockSignals(True)
            self._tick(row, row.checkState(0) == Qt.CheckState.Checked)
            self.blockSignals(False)
            self.viewport().update()
            self.changed.emit()

    def ticked(self) -> list[str]:
        """The folders that are ticked, without those inside them."""
        return [path for path, row in self._rows.items()
                if row.checkState(0) == Qt.CheckState.Checked
                and (row.parent() is None or row.parent().checkState(0) != Qt.CheckState.Checked)]


__all__ = ["FolderTree"]
