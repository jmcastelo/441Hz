"""Hearing what some chords sound like, from a place of the walk's songs where they are played (M57): for who writes chords in the strip of wishes
(`chords_editor`) and does not know them by their names.

What is heard is the harmony alone, as the walk would play it, in the key that it has there. Asked again, the same chords come from another song.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QSize, Signal
from PySide6.QtWidgets import QStyle, QToolButton

from ..analysis.chord_habits import Example
from ..wish_words import KEYS, clock
from ..written_chords import sounding
from .preview import Preview
from .walk_chords import WalkChords

NONE_PLAY = "No song of the walk plays these one after another"


class ChordExamples(QObject):
    changed = Signal()              # others are heard, or none, or there is something else to say

    def __init__(self, known: WalkChords | None = None, sound: Preview | None = None, file: Callable[[int], str | None] = lambda _tid: None, parent=None):
        """`file(track_id)`: what to play of a song; none if there is nothing."""
        super().__init__(parent)
        self.known, self.sound, self._file = known, sound, file
        self.text = ""                          # the chords that are heard, or looked for
        self.said = ""                          # from where they are, or why not
        self._heard: dict[str, int] = {}        # how many places of some chords were heard: the next one is another
        if known is not None and sound is not None:
            known.changed.connect(self._found)
            sound.changed.connect(self._on_sound)

    @property
    def can(self) -> bool:
        return self.known is not None and self.sound is not None

    def toggle(self, text: str) -> None:
        """Play some chords, or stop them if it is those that are heard."""
        if text == self.text:
            self.stop()
            return
        self.stop()
        self.text, self.said = text, "Looking for a song that plays them…"
        self._found()
        self.changed.emit()

    def stop(self) -> None:
        if self.text:
            self.text = ""
            if self.sound is not None:
                self.sound.pause()
            self.changed.emit()

    def _found(self) -> None:
        """A place is known by now, perhaps."""
        if not self.text or self.known is None or self.sound is None or self.sound.playing:
            return
        places = self.known.examples(self.text)
        if places is None:
            return
        turn = self._heard.get(self.text, 0)
        for k in range(len(places)):
            one = places[(turn + k) % len(places)]
            if file := self._file(one.track_id):
                self._heard[self.text] = (turn + k) % len(places) + 1
                self.said = self._words(one)
                self.sound.play(one.track_id, file, one.start, one.end)
                self.changed.emit()
                return
        self.text, self.said = "", NONE_PLAY
        self.changed.emit()

    def _on_sound(self) -> None:
        """It is over, or something else plays."""
        if self.text and self.sound is not None and not self.sound.playing:
            self.text = ""
            self.changed.emit()

    def _words(self, one: Example) -> str:
        song = next((song for song in self.known.songs if song.track_id == one.track_id), None) if self.known is not None else None
        name = f"{song.title} – {song.artist}" if song is not None else f"#{one.track_id}"
        return f"The harmony of {name}, {clock(one.start)}: there {sounding(self.text, one.key)}, in {KEYS[one.key]}"


class HearButton(QToolButton):
    """Plays some chords, and stops them."""

    def __init__(self, examples: ChordExamples, parent=None):
        super().__init__(parent)
        self.text_, self.examples = "", examples
        self.setAutoRaise(True)
        self.setIconSize(QSize(12, 12))
        self.clicked.connect(lambda: self.examples.toggle(self.text_))
        self.use(examples)

    def use(self, examples: ChordExamples) -> None:
        self.examples = examples
        examples.changed.connect(self._show)
        self._show()

    def play(self, text: str) -> None:
        """What it plays when it is clicked."""
        self.text_ = text
        self.setToolTip(f"Hear {text} in a song of the walk; again: in another")
        self._show()

    def _show(self) -> None:
        on = bool(self.text_) and self.examples.text == self.text_
        self.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop if on else QStyle.StandardPixmap.SP_MediaPlay))
        self.setVisible(self.examples.can)
