"""*Like a song…*: which song a mixed walk is to be like, what of it is taken over, and what it plays itself (`like_song`; M57).

The dialog only asks. What the song does then stands in the strip of wishes, as marks that can be changed (`walks_panel.WalksPanel.ask_like`).
"""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..like_song import TAKES
from ..parts import PARTS
from .controls import tick
from .like_list import LikeList
from .like_songs import LikeSongs

SAID = {                    # what can be taken over: how it is called, its tip, whether it is at first
    "section": ("Its sections", "What comes back in the song comes back in the walk; how, is chosen beneath the marks", True),
    "chords": ("Its chords", "The harmony of the walk is asked for the song's chords, section by section", True),
    "key": ("Its key", "Else its chords sound in whichever key the walk's songs play them best", True),
    "tempo": ("Its tempo", "And where it gets faster or slower. Its chords are met more often in a walk whose own Tempo is steady", True),
    "loudness": ("How loud it is", "Softer and louder where the song is. For loud places, loud places of other songs are taken", True),
    "rests": ("Who rests, and when", "Where nobody sings in the song, for instance, nobody does in the walk", True),
    "busy": ("How busy its parts are", "Many notes where the song has many, few where it has few", True),
    "who": ("Which instruments play", "Those that lead the tune, and those that are heard over the others in the harmony. Few songs have the same ones, so "
                                      "its chords are met less well", False),
    "ending": ("How it ends", "If the song fades out, so does the walk, for as long", True)}
A_LINE = 3                  # ticks side by side
TAKEN, KEPT = "walks/like_take/", "walks/like_keep/"


class TakeTicks(QWidget):
    """What is taken over."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ticks = {name: tick(*SAID[name], key=TAKEN + name) for name in TAKES}
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(18)
        self.grid.setVerticalSpacing(2)
        for column in range(A_LINE):
            self.grid.setColumnStretch(column, 1)
        for box in self.ticks.values():
            box.setParent(self)
        self.apply(())

    def apply(self, keep: tuple[str, ...]) -> None:
        """Only what is left to ask for: a song that plays itself brings its beats along, and with its harmony its chords and its key."""
        left = [name for name in TAKES if not (keep and name == "tempo") and not ("rest" in keep and name in ("chords", "key"))]
        for name, box in self.ticks.items():
            self.grid.removeWidget(box)
            box.setVisible(name in left)
        for k, name in enumerate(left):
            self.grid.addWidget(self.ticks[name], *divmod(k, A_LINE))

    @property
    def take(self) -> tuple[str, ...]:
        return tuple(name for name, box in self.ticks.items() if box.isChecked() and box.isVisibleTo(self))


class KeepTicks(QWidget):
    """What the song plays itself."""
    changed = Signal()

    def __init__(self, names: Mapping[str, str], parent=None):
        """`names`: what the walk's lanes are called."""
        super().__init__(parent)
        self.ticks = {lane: tick(names[lane], "This lane is the song itself, from start to end, and the others play with it, on its beats", key=KEPT + lane) for lane in PARTS}
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(18)
        for box in self.ticks.values():
            line.addWidget(box)
            box.toggled.connect(lambda _on: self.changed.emit())
        line.addStretch(1)

    @property
    def keep(self) -> tuple[str, ...]:
        return tuple(lane for lane, box in self.ticks.items() if box.isChecked())


class LikeDialog(QDialog):
    """`track_id`, `take` and `keep` say what was asked for, once accepted."""

    def __init__(self, songs: LikeSongs, names: Mapping[str, str], replaces: bool = False, now: int = -1, parent=None):
        """`names`: of the walk's lanes; `replaces`: there are wishes, whose place these would take; `now`: the song that the walk is like."""
        super().__init__(parent)
        self.setWindowTitle("Like a song")
        self.songs, self._now = songs, now
        self.list, self.take_ticks, self.keep_ticks = LikeList(), TakeTicks(), KeepTicks(names)
        self.words, self.known = QLabel(), QLabel()
        self.words.setWordWrap(True)
        self.words.setText("The walk does what the song you choose does, played by other songs." + (
            " This takes the place of the wishes there are now." if replaces else ""))
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.go = self.buttons.addButton("Walk like it", QDialogButtonBox.ButtonRole.AcceptRole)
        self.go.setToolTip("What the song does is written as marks, which can be changed, and a new walk starts by them")
        column = QVBoxLayout(self)
        column.addWidget(self.words)
        column.addWidget(self.list, 1)
        column.addWidget(self.known)
        for title, ticks in (("Taken over from it:", self.take_ticks), ("Played by the song itself:", self.keep_ticks)):
            column.addWidget(QLabel(title))
            column.addWidget(ticks)
        column.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.list.chosen.connect(lambda _track_id: self._refresh())
        self.list.taken.connect(lambda _track_id: self.accept())
        self.keep_ticks.changed.connect(self._refresh)
        self.finished.connect(lambda _result: songs.rest())
        songs.changed.connect(self._fill)
        self.resize(820, 560)
        self._refresh()
        songs.begin()
        self._fill()

    @property
    def track_id(self) -> int:
        return self.list.track_id

    @property
    def take(self) -> tuple[str, ...]:
        return self.take_ticks.take

    @property
    def keep(self) -> tuple[str, ...]:
        return self.keep_ticks.keep

    def _fill(self) -> None:
        self.list.show_songs(self.songs.songs)
        if self._now >= 0 and self.list.choose(self._now):      # (once: then it is up to who looks)
            self._now = -1
        there, left = len(self.songs.songs), self.songs.left
        self.known.setVisible(left != [] or not there)
        self.known.setText("Reading the songs…" if left is None else f"How well can each be followed? {there} of {there + len(left)} songs so far…" if left
                           else "None of the walk's songs has sections and bars of four beats that are known.")

    def _refresh(self) -> None:
        self.go.setEnabled(self.track_id >= 0)
        self.take_ticks.apply(self.keep)
