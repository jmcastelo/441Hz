"""The mixer of a walk that mixes parts: how loud each of its four lanes is heard.

These sliders are not those of *My mix*. They begin at full with every walk, and are gone with it, so that no walk begins with a
lane off that nobody remembers. The walk exported to a file has its lanes as they are set here.
"""

from __future__ import annotations

from PySide6.QtCore import Signal

from ..analysis.parts import LABELS, relative_db, song_power
from ..mix import Sliders
from ..parts_sound import PartsStream
from ..parts_walk import PartsPlan
from .hands import Hands
from .state import AppState

TYPICAL = 0.02          # the mean square of a song, when that of the walk's first one is not known


class LaneMixer(Hands):
    begun = Signal()            # there is another walk that mixes parts, or none any more

    def __init__(self, state: AppState, stream: PartsStream, parent=None):
        super().__init__(parent)
        self.state, self.stream = state, stream
        self.plan: PartsPlan | None = None
        self._sliders, self._power = Sliders(), TYPICAL

    @property
    def sliders(self) -> Sliders:
        return self._sliders

    @property
    def rows(self) -> tuple[str, ...]:
        """The lanes, from top to bottom as the parts of a song: all four, as the song that the walk begins with has them all, also
        where nobody is to play later."""
        return () if self.plan is None else tuple(lane for lane in LABELS if lane in self.plan.lanes)

    @property
    def gains(self) -> dict[str, float]:
        """{lane: how much of it is heard}."""
        return {lane: self._sliders.gain(lane) for lane in self.rows}

    # --- the walk ----------------------------------------------------------------------------

    def begin(self, plan: PartsPlan | None) -> None:
        """Another walk, with every lane at full; or none that mixes parts."""
        self.plan, self._power = plan, TYPICAL
        self._set(Sliders())
        if plan is not None:
            try:                    # its lanes are made as loud as its first song's parts
                self._power = song_power(self.state.project.parts.levels(plan.track_id)) or TYPICAL
            except (OSError, ValueError, KeyError):     # removed meanwhile, or damaged
                pass
        self.begun.emit()

    def go_on(self, plan: PartsPlan) -> None:
        """The same walk, planned again: the sliders stay."""
        self.plan = plan
        self.changed.emit()

    def full(self) -> None:
        """All of them as the walk has them."""
        self._set(Sliders())

    def _by_hand(self, sliders: Sliders) -> None:
        self._set(sliders)

    def _set(self, sliders: Sliders) -> None:
        self._sliders = sliders
        self.stream.gains = self.gains
        self.changed.emit()

    # --- now ---------------------------------------------------------------------------------

    def levels(self, seconds: float) -> dict[str, float]:
        """{lane: how loud it is heard at this moment of the walk}, in dB beside the song that the walk began with."""
        return {lane: float(relative_db(power, self._power)) for lane, power in self.stream.loudness(seconds).items()}

    def who(self, seconds: float) -> dict[str, str]:
        """{lane: the part or the instrument that plays there}, of those where somebody does."""
        return {} if self.plan is None else {lane: piece.source for lane, piece in self.plan.sounding(seconds).items()}
