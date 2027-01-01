"""How high the lanes of a mixed walk are (`part_lanes`), and the rows of wishes above them (`wish_rows`): by themselves, or as a hand made them.

A hand takes the lower edge of a lane, and all lanes get the same height; or that of a row, and this row alone gets another, as one wants room
for the numbers of one and not of all. Both are remembered. By themselves the lanes are as high as there is room for, up to a usual height. A hand
never makes them higher than there is room for (`LaneHeight.room`), which `PartLanes` counts: the rows give way and are scrolled, until two are left.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from PySide6.QtCore import QSettings

from ..wishes import GLIDES, Row

LEAST, USUAL = 20.0, 46.0       # pixels: lanes are never lower, and by themselves no higher; rows are never lower either
GAP = 2                         # between lanes, and between a lane's pieces
NAMES, CHORDS, NUMBERS = 26, 30, 38     # by itself: a row of names, one of chords, and one of numbers
MOST = 240.0                    # a row
GRAB = 3                        # so near to the middle of the gap under an edge the hand takes it
LANES, ROWS = "walks/lanes_height", "walks/rows_heights"


@dataclass(frozen=True)
class Hold:
    """An edge in the hand."""
    parts: int          # how many lanes or rows lie above it, and grow with it
    height: float       # of one of them, when it was taken
    y: float            # where on the screen


class EdgeHand:
    """The hand on a lower edge. It goes by the screen: in the picture the edge may move while it is held."""

    def __init__(self):
        self.hold: Hold | None = None
        self._moved = False

    def take(self, parts: int, height: float, y: float) -> None:
        self.hold, self._moved = Hold(parts, height, y), False

    def height(self, y: float) -> float | None:
        """What the hand at `y` of the screen makes of the height; nothing before it has moved."""
        if self.hold is None or not (self._moved or y != self.hold.y):
            return None
        self._moved = True
        return max(LEAST, self.hold.height + (y - self.hold.y) / self.hold.parts)

    def leave(self) -> bool:
        """Lets go; whether it had moved."""
        moved, self.hold, self._moved = self._moved, None, False
        return moved


class LaneHeight:
    def __init__(self, lanes: int):
        self.lanes, self.hand = lanes, EdgeHand()
        self.room = math.inf            # the greatest height there is room for
        saved = QSettings().value(LANES, 0.0, type=float)
        self.own: float | None = saved if isinstance(saved, float) and saved >= LEAST else None      # as a hand made it; none: by itself

    @property
    def wanted(self) -> float:
        return USUAL if self.own is None else self.own

    def within(self, height: float) -> float:
        """A lane's height in a picture so high."""
        return min(max(height / self.lanes - GAP, LEAST), self.wanted)

    def total(self, lane: float) -> int:
        """How high the lanes are together."""
        return math.ceil(self.lanes * (lane + GAP))

    def edge_at(self, y: float, lane: float) -> int | None:
        """Which lane's lower edge is at `y`, if one is: how many lanes end there."""
        n = round(y / (lane + GAP))
        return n if 1 <= n <= self.lanes and abs(y - n * (lane + GAP) + GAP / 2) <= GRAB else None

    def drag(self, y: float) -> bool:
        """The hand is at `y` of the screen now; whether that changes anything."""
        before, height = self.own, self.hand.height(y)
        if height is not None:
            self.own = min(height, self.room)
        return self.own != before

    def leave(self) -> None:
        if self.hand.leave():
            QSettings().setValue(LANES, self.own)

    def by_itself(self) -> None:
        """As if no hand had been there."""
        self.own = None
        QSettings().remove(LANES)


class RowHeights:
    def __init__(self):
        self.hand, self._held = EdgeHand(), ""
        self.own: dict[str, float] = _saved_rows()      # those that a hand made, by the rows' names

    @staticmethod
    def _name(row: Row) -> str:
        return f"{row.lane} {row.what}".strip()

    def of(self, row: Row) -> float:
        usual = NUMBERS if row.what in GLIDES else CHORDS if row.what == "chords" else NAMES
        return self.own.get(self._name(row), usual)

    def take(self, row: Row, y: float) -> None:
        self._held = self._name(row)
        self.hand.take(1, self.of(row), y)

    def drag(self, y: float) -> bool:
        before, height = self.own.get(self._held), self.hand.height(y)
        if height is not None:
            self.own[self._held] = min(height, MOST)
        return self.own.get(self._held) != before

    def leave(self) -> None:
        if self.hand.leave():
            self._save()

    def by_itself(self, row: Row) -> None:
        self.own.pop(self._name(row), None)
        self._save()

    def _save(self) -> None:
        QSettings().setValue(ROWS, json.dumps(self.own))


def _saved_rows() -> dict[str, float]:
    try:
        saved = json.loads(str(QSettings().value(ROWS, "{}")))
        return {str(name): min(max(float(height), LEAST), MOST) for name, height in saved.items()}
    except (ValueError, TypeError, AttributeError):         # (what stands there is none of ours)
        return {}
