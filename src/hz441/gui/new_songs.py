"""What songs get when they join the library, besides their analysis: their chords, their parts, the instruments and the notes of
these. The ticks for it in the Library window, kept between sessions, and what that costs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QWidget

from ..collection import CHORDS, INSTRUMENTS, NOTES, PARTS, Collection
from ..project import Project
from . import chords_dialog, notes_dialog, parts_dialog
from .music_folders import looks_alone
from .runners import music_of, span_text

KEYS = {CHORDS: "new/chords", PARTS: "new/parts", INSTRUMENTS: "new/instruments", NOTES: "new/notes"}
OF_PARTS = {INSTRUMENTS, NOTES}     # with the parts only, and only on a graphics card
ALONE_KEY = "new/alone"             # whether the work starts by itself, after the look that 441Hz takes when it opens
TEXTS = {CHORDS: "chords", PARTS: "parts", INSTRUMENTS: "and instruments", NOTES: "and the notes of these"}
TIPS = {CHORDS: "Their chords are heard, as well as you chose the last time",
        PARTS: "They are separated into drums, bass, voice and the rest, by what you chose the last time",
        INSTRUMENTS: "The rest is separated too, into the instruments each song has. This needs a graphics card",
        NOTES: "A network reads the notes of their parts, once they have been separated. This needs a graphics card"}


def wanted(project: Project) -> set[str]:
    """What is ticked. At first that is what most of the library has."""
    settings = QSettings()
    usual = project.usual_work() if any(not settings.contains(key) for key in KEYS.values()) else set()
    kinds = {kind for kind, key in KEYS.items() if settings.value(key, kind in usual, bool)}
    return _with_parts(kinds)


def _with_parts(kinds: set[str]) -> set[str]:
    return kinds if PARTS in kinds and parts_dialog.instruments_possible() else kinds - OF_PARTS


def starts_alone() -> bool:
    return QSettings().value(ALONE_KEY, False, bool)


class NewSongs(QWidget):
    """The ticks."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.boxes = {kind: QCheckBox(text) for kind, text in TEXTS.items()}
        self.alone = QCheckBox("Start by itself when 441Hz opens")
        self.alone.setToolTip("When 441Hz opens, it looks for new songs in your music folders. With this tick it also analyses those that\n"
                              "joined your library, and gives them what is ticked here. Without it, they wait for you.")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Songs that join your library also get their"))
        for kind, box in self.boxes.items():
            box.setToolTip(TIPS[kind])
            box.toggled.connect(lambda on, kind=kind: self._toggled(kind, on))
            row.addWidget(box)
        row.addStretch(1)
        row.addWidget(self.alone)
        self.alone.toggled.connect(lambda on: QSettings().setValue(ALONE_KEY, on))

    def read(self, project: Project) -> None:
        """Show what is ticked."""
        kinds = wanted(project)
        for kind, on in [*((kind, kind in kinds) for kind in KEYS), (None, starts_alone())]:
            box = self.boxes[kind] if kind else self.alone
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self._show_of_parts()
        self.alone.setVisible(looks_alone())

    def _show_of_parts(self) -> None:
        for kind in OF_PARTS:
            self.boxes[kind].setVisible(self.boxes[PARTS].isChecked() and parts_dialog.instruments_possible())

    def _toggled(self, kind: str, on: bool) -> None:
        QSettings().setValue(KEYS[kind], on)
        self._show_of_parts()
        self.changed.emit()

    @property
    def kinds(self) -> set[str]:
        return _with_parts({kind for kind, box in self.boxes.items() if box.isChecked()})

    def cost(self, collection: Collection, songs: Sequence[int], model_dir: Path) -> tuple[str, float]:
        """Of what is ticked, for these songs as they join: what they get and how long it takes, "" for nothing, and the bytes."""
        tracks, kinds, said, size = collection.songs, self.kinds, [], 0.0
        there = [s for s in songs if tracks[s].found]
        if CHORDS in kinds:
            have = {"btc": collection.work[CHORDS], "tsumugi": collection.better - collection.no_lowest}
            choice = chords_dialog.last_choice(model_dir)
            networks, runner = choice or (("btc",), None)
            lack = {n: [s for s in there if s not in have[n]] for n in networks}
            if any(lack.values()):
                seconds, more = chords_dialog.cost({n: music_of(tracks, ids) for n, ids in lack.items()}, runner,
                                                   max(map(len, lack.values())))
                said.append(_took("chords", seconds if choice else None))
                size += more
        if PARTS in kinds:
            instruments, have = INSTRUMENTS in kinds, collection.work[PARTS]
            runner = parts_dialog.last_choice(model_dir, instruments)
            if lack := [s for s in there if s not in (collection.instruments if instruments else have)]:
                seconds, more = parts_dialog.cost(music_of(tracks, lack), music_of(tracks, [s for s in lack if s in have]), runner,
                                                  len(lack), instruments)
                said.append(_took("parts and instruments" if instruments else "parts", seconds))
                size += more
        if NOTES in kinds and (lack := [s for s in there if s not in collection.notes]):
            seconds, more = notes_dialog.cost(music_of(tracks, lack), notes_dialog.last_choice(model_dir))
            said.append(_took("notes", seconds))
            size += more
        return " and their ".join(said), size


def _took(what: str, seconds: float | None) -> str:
    return f"{what} (about {span_text(seconds)})" if seconds is not None else f"{what} (how long that takes is not known yet)"


__all__ = ["NewSongs", "starts_alone", "wanted"]
