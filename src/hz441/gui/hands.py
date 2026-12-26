"""What can be done by hand to the rows of a mixer, whatever they are the sliders of: a song's parts, or the lanes of a walk."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QObject, Signal

from ..mix import Sliders


class Hands(QObject):
    changed = Signal()          # the sliders are elsewhere

    @property
    def sliders(self) -> Sliders:
        """Those in force."""
        raise NotImplementedError

    def _by_hand(self, sliders: Sliders) -> None:
        """These from now on."""
        raise NotImplementedError

    # Each in a song, or a walk, with these `rows`.

    def move(self, part: str, gain: float, rows: Sequence[str]) -> None:
        """A slider. It is always heard: a part that was silent is so no more."""
        self._by_hand(self.sliders.by_hand(rows).heard_again(part, rows).moved(part, gain))

    def turn_off(self, part: str, off: bool, rows: Sequence[str]) -> None:
        self._by_hand(self.sliders.by_hand(rows).turned_off(part, off))

    def leave_alone(self, part: str, alone: bool, rows: Sequence[str]) -> None:
        self._by_hand(self.sliders.by_hand(rows).left_alone(part, alone))
