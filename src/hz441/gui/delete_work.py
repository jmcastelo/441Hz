"""Asking what of some songs' work is to be deleted, and how much room that frees."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QLabel, QVBoxLayout

from ..collection import ANALYSED, CHORDS, PARTS
from ..old_analyses import size_text

WORK = {PARTS: "The separated parts of {songs}, with their notes", CHORDS: "The chords heard of {songs}",
        ANALYSED: "The analysis of {songs}, set aside"}
AGAIN = {PARTS: "Separating songs again takes as long as the first time.", CHORDS: "Hearing them again takes as long as the first time.",
         ANALYSED: "Songs of your library keep theirs, as they need it. These are analysed again if they come back."}
NETWORKS = {PARTS: "The networks that separate songs and read their notes", CHORDS: "The networks that hear chords"}


class DeleteWorkDialog(QDialog):
    """Nothing is ticked at first, and nothing is deleted here: `kinds`, `networks` and `size` say what was asked for."""

    def __init__(self, work: Mapping[str, tuple[Sequence[int], int]], networks: Mapping[str, int], parent=None):
        """`work`: {kind: (songs that have it, bytes)}; `networks`: {kind of work they do: bytes}."""
        super().__init__(parent)
        self.setWindowTitle("Delete work")
        intro = QLabel("Your music files are not touched, and the songs stay where they are.")
        intro.setWordWrap(True)
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setHorizontalSpacing(30)
        grid.setVerticalSpacing(0)
        self.boxes: dict[tuple[str, str], QCheckBox] = {}
        self._sizes: dict[tuple[str, str], int] = {}

        def add(key: tuple[str, str], text: str, size: int, about: str) -> None:
            box = self.boxes[key] = QCheckBox(text)
            box.toggled.connect(self._update)
            self._sizes[key] = size
            note = QLabel(about)
            note.setStyleSheet("color: gray; margin-left: 22px; margin-bottom: 8px;")
            at = grid.rowCount()
            grid.addWidget(box, at, 0)
            grid.addWidget(QLabel(size_text(size)), at, 1, Qt.AlignmentFlag.AlignRight)
            grid.addWidget(note, at + 1, 0, 1, 2)

        for kind in WORK:
            if kind in work:
                songs, size = work[kind]
                add(("work", kind), WORK[kind].format(songs=f"{len(songs):,} song{'s' * (len(songs) != 1)}"), size, AGAIN[kind])
        if networks:
            rest = QLabel("Not of these songs, but for all:")
            rest.setStyleSheet("margin-top: 10px; margin-bottom: 6px;")
            grid.addWidget(rest, grid.rowCount(), 0, 1, 2)
        for kind, size in networks.items():
            add(("network", kind), NETWORKS[kind], size, "Downloaded again when they are needed.")
        self.total = QLabel()
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.start = box.addButton("Delete", QDialogButtonBox.ButtonRole.AcceptRole)
        self.start.setAutoDefault(False)
        box.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.addWidget(intro)
        layout.addLayout(grid)
        layout.addStretch(1)
        layout.addWidget(self.total)
        layout.addWidget(box)
        self._update()

    def _ticked(self, of: str) -> list[str]:
        return [kind for (what, kind), box in self.boxes.items() if what == of and box.isChecked()]

    @property
    def kinds(self) -> list[str]:
        return self._ticked("work")

    @property
    def networks(self) -> list[str]:
        return self._ticked("network")

    @property
    def freed(self) -> int:
        return sum(self._sizes[key] for key, box in self.boxes.items() if box.isChecked())

    def _update(self, *_) -> None:
        ticked = any(box.isChecked() for box in self.boxes.values())
        self.start.setEnabled(ticked)
        self.total.setText(f"<b>{size_text(self.freed)}</b> would be freed. This cannot be undone." if ticked else "Tick what is to go.")


__all__ = ["DeleteWorkDialog"]
