"""The lanes of a walk that mixes parts (`parts_walk`): a list, and what each of them does (M58).

Until M58 a lane was one of the four `parts.PARTS`, and what it does was written wherever it did it. A lane is now a `Lane`, which says all of that, and
a walk has a list of them, from top to bottom (`lanes_of`): the `FOUR` that every walk has, and below them those that were `Added` (`WalkOptions.mix_more`).

A **part** is a sound of a song, a **lane** a place in the walk. The four lanes have the names of the parts that they begin with, as the starting song
is played whole, but soon others may play there: the lane *rest* is that of the harmony, and the lane *voice* that of the tune.

| Lane | Work | How its pieces are chosen |
|---|---|---|
| drums | the beat | beside the drums before them, by their groove; they have no notes |
| bass | the bass | beside the harmony, by the chords and the notes that it plays |
| rest | the harmony | by what it goes on from; it leads the others |
| voice | the tune | beside the harmony, as the bass; an instrument only where it leads its own song |

An added lane is played by whom one likes, and has a **role** (`ROLES`), which says when it plays and what it listens to (`parts_added`):

| Role | When it plays | What it listens to |
|---|---|---|
| company | all the time, where something fits | the chords, and the notes of the harmony and of the lanes above it |
| answer | where the tune rests | the same; an instrument only where it leads its own song |
| second | as company, beside the tune | the same; an instrument only where it leads its own song |
| with | when another lane plays, and no longer | the notes and the rhythm of that one too |

A patchwork alone can have them: in a handover whole songs pass over to each other. No Qt.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .analysis.parts import label
from .parts.instruments import INSTRUMENTS
from .parts.voices import SINGERS

if TYPE_CHECKING:
    from .walk import WalkOptions
    from .wishes import Wishes

OWN_PARTS = {"mix_harmony": "rest", "mix_tune": "voice", "mix_drums": "drums"}      # who plays, as walk options: each lane its own part

ROLES = {"company": "Company", "answer": "Answers", "second": "Second tune", "with": "Partner"}       # of an added lane, and what one is called that several may play
ADDED = ("fifth", "sixth", "seventh", "eighth")         # the names that there are for them: no walk has more


@dataclass(frozen=True)
class Added:
    """A lane beside the first four, as an option of the walk."""
    key: str                            # one of `ADDED`: what its lane is called in plans, wishes and recipes
    players: tuple[str, ...]            # who may play there: of `EVERYONE`
    role: str = "company"
    beside: str = ""                    # *with*: the lane that it plays with, one above it


@dataclass(frozen=True)
class Lane:
    """What is said of its pieces holds for a patchwork: in a handover whole songs pass over to each other."""
    key: str                            # its name in plans, wishes and recipes
    part: str                           # the part of the starting song that it begins with, and is as loud as
    name: str                           # what it is called, if that part alone may play there,
    work: str                           # and if others may
    sources: tuple[str, ...]            # the parts and instruments that can play there,
    players: tuple[str, ...]            # and those that may in this walk, where nobody else is asked for
    needs: tuple[float, float]          # the share of a piece's beats in which one of them must play, and its mean level (dB beside the song)
    long: int                           # how long its pieces are, in piece lengths
    first: float                        # where it first leaves the starting song, in piece lengths; 0: it does not begin with it
    fade: float                         # s: its crossfades
    alike: float = 0.0                  # how much alike its notes have to be to those of before to come back with its section (`parts_returns`)
    notes: bool = True                  # it has notes, and with them a key; if not, it is known by its groove
    tune: bool = False                  # an instrument plays there only where it leads its song, and pieces are cut where it is quiet
    role: str = ""                      # of an added one; the first four have none
    partner: str = ""                   # *with*: the lane that it plays with
    least: float = -math.inf            # the agreement with the harmony under which a piece is not played

    @property
    def beside(self) -> bool:
        """Whether its pieces are chosen beside the harmony, by the chords and the notes that it plays."""
        return self.notes and self.key != "rest"


FOUR = {lane.key: lane for lane in (
    Lane("drums", "drums", "Drums", "Drums", ("drums", "percussion"), ("drums",), (0.95, -24.0), 2, 1.0, 0.03, notes=False),
    Lane("bass", "bass", "Bass", "Bass", ("bass",), ("bass",), (0.9, -26.0), 1, 1.5, 0.06, 0.35),
    Lane("rest", "rest", "Rest", "Harmony", ("rest", *(name for name in INSTRUMENTS if name != "percussion")), ("rest",), (0.9, -20.0), 2, 2.0, 0.08, 0.45),
    Lane("voice", "voice", "Voice", "Tune", ("voice", *INSTRUMENTS), ("voice",), (0.65, -20.0), 1, 2.5, 0.08, 0.3, tune=True))}

EVERYBODY = ",".join(FOUR["voice"].sources)
EVERYONE = ("voice", *SINGERS, *INSTRUMENTS)            # who may play in an added lane
BANDS = {                   # who plays, by name: the options of each choice
    "parts": OWN_PARTS,
    "leads": OWN_PARTS | {"mix_tune": EVERYBODY},
    "winds": OWN_PARTS | {"mix_harmony": "piano", "mix_tune": "trumpet,low brass,saxophone,woodwinds"},
    "any": OWN_PARTS | {"mix_harmony": "piano,organ,synthesiser,electric guitar,acoustic guitar,plucked strings", "mix_tune": EVERYBODY}}


def lanes_of(options: WalkOptions) -> dict[str, Lane]:
    """The lanes of a walk with these options, from top to bottom, and who may play in each: if nobody, it rests. That of the harmony cannot, and
    an added one has somebody."""
    lanes = dict(FOUR)
    for option, key in OWN_PARTS.items():
        names, lane = {name for name in getattr(options, option).split(",") if name}, lanes[key]
        if strange := names - set(lane.sources):
            raise ValueError(f"the lane '{key}' cannot play '{sorted(strange)[0]}'")
        lanes[key] = dataclasses.replace(lane, players=tuple(name for name in lane.sources if name in names))
    if not lanes["rest"].players:
        raise ValueError("somebody has to carry the harmony")
    for one in options.mix_more if options.mix == "patchwork" else ():
        lanes[one.key] = _added(one, lanes)
    return lanes


def _added(one: Added, above: Mapping[str, Lane]) -> Lane:
    """What an added lane does, below these. It needs its instrument no louder than the bass is asked to be: cellos are soft in their songs."""
    if one.key not in ADDED or one.key in above:
        raise ValueError(f"there can be no lane '{one.key}' here")
    if one.role not in ROLES:
        raise ValueError(f"'{one.role}' is no role of a lane")
    if (one.role == "with") != bool(one.beside) or (one.beside and (one.beside not in above or not above[one.beside].notes)):
        raise ValueError(f"the lane '{one.key}' cannot play with '{one.beside or 'nobody'}'")
    tune = one.role in ("answer", "second")
    sources = tuple(name for name in EVERYONE if not tune or name != "percussion")
    if strange := set(one.players) - set(sources):
        raise ValueError(f"the lane '{one.key}' cannot play '{sorted(strange)[0]}'")
    players = tuple(name for name in sources if name in one.players)
    if not players:
        raise ValueError(f"somebody has to play in the lane '{one.key}'")
    return Lane(one.key, players[0], label(players[0]), ROLES[one.role], sources, players, (0.65, -26.0), 1, 0.0, 0.08, 0.3, notes=players != ("percussion",), tune=tune,
                role=one.role, partner=one.beside, least=0.5)


def heard_by(lanes: Mapping[str, Lane], key: str, everybody: bool = False) -> list[str]:
    """The lanes whose notes an added one hears beside the harmony's: that of the tune, and the added ones above it. `everybody`: whom a piece that is put
    among others has to get on with: those below it too, and the tune hears the added ones."""
    order, mine = list(lanes), lanes[key]
    if not mine.notes or not (mine.role or (mine.tune and everybody)):
        return []
    return [other for other, lane in lanes.items() if other != key and lane.beside and (lane.role or lane.tune)
            and (everybody or order.index(other) < order.index(key))]


def band_of(options: WalkOptions) -> dict[str, tuple[str, ...]]:
    """{lane: the parts and instruments that may play there}."""
    return {key: lane.players for key, lane in lanes_of(options).items()}


def lane_names(options: WalkOptions | None = None, wishes: Wishes | None = None) -> dict[str, str]:
    """What the lanes of a walk with these options and wishes are called: after their part, or after their work if others may play there; the second of
    a name is the 2nd. Without options, or in a handover, after their part."""
    if options is None or options.mix != "patchwork":
        return {key: lane.name for key, lane in FOUR.items()}
    lanes = lanes_of(options)
    rows = {row.lane: row for row in wishes.rows if row.what == "who"} if wishes is not None else {}
    asked = {key for key, row in rows.items() if key in lanes and any(set(row.names(k)) - {lanes[key].part} for k in range(len(row.marks)))}
    called = [lane.work if lane.players != (lane.part,) or key in asked else lane.name for key, lane in lanes.items()]
    return {key: f"{name} {n}" if (n := called[:k + 1].count(name)) > 1 else name for k, (key, name) in enumerate(zip(lanes, called))}


def others_may(lane: str, names: Mapping[str, str]) -> bool:
    """Whether a lane that is called so (`lane_names`) may be played by others than the part that it begins with, if it begins with one, or than the
    one that it is called after: then one wants to know who plays."""
    if lane not in FOUR:
        return names[lane].rstrip("0123456789 ") in ROLES.values()
    return not FOUR[lane].first or names[lane] != FOUR[lane].name
