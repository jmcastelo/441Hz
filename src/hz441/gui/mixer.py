"""*My mix*: what the sliders of the player's mixer say, and the song that sounds as they do.

The mix is one of the choices of what is heard, beside the whole song and each of its parts (`Player.part`, `MIX`). Doing anything
to it by hand chooses it, so there is no slider that moves and changes nothing. It is kept between sessions, and waits: the player
always begins with the whole song.

The sliders in force are those of a ready-made mix (`mix.MIXES`), or of *My own* (`MINE`), the last one that was set by hand:
moving a slider of any other makes one's own of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSettings

from ..mix import MIXES, RECORDED, Desk, Sliders, SongMix, own_rows, players_of, sound_of
from .hands import Hands
from .mix_choice import MINE
from .mix_writer import MixWriter
from .player import MIX, Player
from .state import AppState

KEPT_OWN, KEPT_MIX = "mixer/own", "mixer/mix"       # the settings: the sliders of `MINE`, and which mix is in force


class Mixer(Hands):
    def __init__(self, state: AppState, player: Player, parent=None):
        super().__init__(parent)
        self.state, self.player = state, player
        self.own = Sliders.read(str(QSettings().value(KEPT_OWN, "")))
        kept = str(QSettings().value(KEPT_MIX, ""))
        self.mix = kept if kept in (*MIXES, MINE) else RECORDED if self.own == Sliders() else MINE     # the one in force
        self.desk = Desk(MIXES.get(self.mix, self.own))
        self.writer = MixWriter(self)
        player.mixed = self.recipe

    @property
    def sliders(self) -> Sliders:
        return self.desk.sliders

    def recipe(self, track_id: int, what: str = MIX) -> SongMix | None:
        """The mix of a song, or `what` player alone, if it has been separated and all its files are there, its own too."""
        store, track = self.state.project.parts, self.state.project.tracks().get(track_id)
        if track is None or not store.exists(track_id) or not Path(track.path).exists():
            return None
        try:
            names = players_of(store, track_id)
            if all(sound_of(store, track_id, name).is_file() for name in names):
                if what == MIX:
                    return SongMix.of(store, track_id, track.path, self.desk, self.state.project.store)
                if what in names:
                    return replace(SongMix.of(store, track_id, track.path, Desk(Sliders(alone=frozenset({what})))), only=what)
        except (OSError, ValueError):               # removed meanwhile, or damaged
            pass
        return None

    # --- which mix ---------------------------------------------------------------------------

    def _by_hand(self, sliders: Sliders) -> None:
        self.own = sliders
        QSettings().setValue(KEPT_OWN, sliders.text())
        self.choose(MINE)

    def choose(self, mix: str) -> None:
        """One of `MIXES`, or `MINE`. It is heard at once; only `RECORDED` leaves that to the bar, as it sounds like the song."""
        self.mix, self.desk.sliders = mix, MIXES.get(mix, self.own)
        QSettings().setValue(KEPT_MIX, mix)
        self.changed.emit()
        if mix != RECORDED:
            self.player.set_part(MIX)

    # --- what is heard ------------------------------------------------------------------------

    def gains(self, heard: str, names: Sequence[str], rows: Sequence[str]) -> tuple[list[float], list[float]]:
        """How much of each player is heard, and how much while it leads, when this is what the player plays
        (`Player.heard_part`)."""
        if heard == MIX:
            here = self.sliders.among(rows)
            return [here.gain(name) for name in names], [here.gain(name, True) for name in names]
        alike = [float(not heard or heard in own_rows(name)) for name in names]
        return alike, alike

    # --- as a file ---------------------------------------------------------------------------

    def save(self, path: str | Path, track_id: int) -> str:
        """Writes the song as mixed, in the background (`writer`). What is in the way, if anything is: music is never replaced."""
        path = Path(path)
        path = path if path.suffix.lower() == ".wav" else path.with_name(path.name + ".wav")
        recipe, project = self.recipe(track_id), self.state.project
        if recipe is None:
            return "This song cannot be mixed any more"
        there = path.resolve()
        if str(there) in project.library.paths():
            return f"{path.name} is a song of your library: choose another name"
        if there.is_relative_to(project.parts.folder.resolve()):
            return "That folder is for the separated parts: choose another"
        self.writer.write(path, recipe)
        return ""

    def shutdown(self) -> None:
        self.writer.shutdown()
