"""*My mix*: what the sliders of the player's mixer say, and the song that sounds as they do.

The mix is one of the choices of what is heard, beside the whole song and each of its parts (`Player.part`, `MIX`). Doing anything
to it by hand chooses it, so there is no slider that moves and changes nothing. It is kept between sessions, and waits: the player
always begins with the whole song.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QObject, QSettings, Signal

from ..mix import Desk, Sliders, SongMix, players
from ..parts import PARTS
from .player import MIX, Player
from .state import AppState

KEPT = "mixer/own"      # the setting


class Mixer(QObject):
    changed = Signal()          # the sliders are elsewhere

    def __init__(self, state: AppState, player: Player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.desk = Desk(Sliders.read(str(QSettings().value(KEPT, ""))))
        player.mixed = self.recipe

    @property
    def sliders(self) -> Sliders:
        return self.desk.sliders

    def recipe(self, track_id: int) -> SongMix | None:
        """The mix of a song, if it has been separated and all its files are there."""
        store, track = self.state.project.parts, self.state.project.tracks().get(track_id)
        if track is None or not store.exists(track_id):
            return None
        try:
            if all(store.has(track_id, name) for name in players(store.instruments(track_id))):
                return SongMix.of(store, track_id, track.path, self.desk)
        except (OSError, ValueError):               # removed meanwhile, or damaged
            pass
        return None

    # --- by hand ---------------------------------------------------------------------------

    def move(self, part: str, gain: float, rows: Sequence[str]) -> None:
        """A slider. It is always heard: a part that was silent among the `rows` of the song is so no more."""
        self._by_hand(self.sliders.heard_again(part, rows).moved(part, gain))

    def turn_off(self, part: str, off: bool) -> None:
        self._by_hand(self.sliders.turned_off(part, off))

    def leave_alone(self, part: str, alone: bool) -> None:
        self._by_hand(self.sliders.left_alone(part, alone))

    def as_recorded(self) -> None:
        """Every slider at full, and nothing off or alone. What is heard stays the choice of the bar."""
        self._set(Sliders())

    def _by_hand(self, sliders: Sliders) -> None:
        self._set(sliders)
        self.player.set_part(MIX)

    def _set(self, sliders: Sliders) -> None:
        self.desk.sliders = sliders
        QSettings().setValue(KEPT, sliders.text())
        self.changed.emit()

    # --- what is heard ------------------------------------------------------------------------

    def gains(self, heard: str, names: Sequence[str], rows: Sequence[str]) -> list[float]:
        """How much of each player is heard, when this is what the player plays (`Player.heard_part`)."""
        if heard == MIX:
            here = self.sliders.among(rows)
            return [here.gain(name) for name in names]
        return [float(not heard or name == heard or (heard == "rest" and name not in PARTS)) for name in names]
