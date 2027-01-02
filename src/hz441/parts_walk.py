"""Walks that mix parts (M45): the drums, the bass, the rest and the voice of different songs playing together.

A walk (`walk.py`) is a chain of jumps from song to song. Here there are several chains, the *lanes* (`lanes`), over one
beat, and at every moment they must agree: one for each part of a song. Two forms:

- **patchwork**: each lane goes from song to song by itself, and they change at different moments. The *rest* leads the
  harmony, as it has the most chords in it: a piece of it follows the one before by the chord that was due. The bass and the
  voice are chosen to agree with what the rest plays meanwhile, the drums to keep the groove of the drums before them;
- **handover**: one song at a time; the next one comes in lane by lane, drums, bass, rest and voice, where its chords agree
  best with those of the song that leaves.

**Who plays** (M52). In a patchwork a lane need not play the part it is named after: the *sources* a lane may take are options
(`lanes_of`; the choices that have a name are `lanes.BANDS`), and each piece takes one of them, whichever fits best. The harmony, the
lane *rest*, can be carried by an instrument that was separated from the rest, the better the more of its chords it plays
(`chord_tones`); and the tune, the lane *voice*, too, but only where the instrument leads its song (`analysis.lead`). The
starting song is always played whole, in its four parts. Two sources of one song that hold the same sound, as its rest and its
piano, never play at once (`doubled`).

**The beat.** The song that carries the harmony plays as it was recorded, and its beats are the walk's: the other lanes are laid
on them, beat by beat (`lay.py`). When the harmony goes on to another song, the tempo steps to that song's, by no more than the
others may be stretched; in a handover it passes from one song to the next over the change (`_pass_on`). The walk's beats are then
a list that grows with the harmony (`PartsPlan.grid`), so nobody else is planned further than it is. Or the beat is steady
(`mix_steady`), the starting song's or one that is set, and everybody is laid on it.

**What can be played** (`Material`): songs separated into parts, whose bars have four beats and are known. Every piece starts
on the first beat of a bar and lasts whole bars (in a handover the lanes of a song enter inside a bar or two).

**How long a piece is.** In a patchwork the bass and the tune stay with a song as long as it fits (`mix_fit`, `parts_draft`), and the length that is
asked for is what comes out on average; the harmony and the drums take twice that on average, and leave a song where another can best go on. Or all pieces are alike.

**Agreement.** With p_b(c) the chance of chord c at beat b (`analysis.harmony`), a piece moved up by r semitones and the
chords q that sound agree at a beat by Σ_c q_b(c) · p_b(c − r); over the piece as in the search by chords
(`analysis.same_chords`): every chord weighs the same, and the lower of the two sides' means counts. A piece is worth

    agreement − 0.05 · |log₂(d/d₀)| / log₂ 1.12 − 0.015 · |r|

with d its beat and d₀ the walk's there: bending it costs a little. In a patchwork the bass and the voice are compared with the *notes*
of the rest too, `NOTES` times how well they fit (`analysis.note_fit`): two parts on the same chord may still play a semitone
beside each other. The rest also looks ahead: among its best next pieces
one is preferred that a bass and a voice of the library agree with. Alone, that would choose music that stays on one chord,
as anything agrees with it; so few changes of chord cost. Left out are pieces that would be stretched or moved by more
than the options allow, those in which the part does not play, and songs heard lately.

**Alike sounds** (`mix_alike`). A piece also loses that much times u, how unlike the harmony it sounds: with D the distance between
the means of two passages in the blocks of measures that tell the sound and not the harmony (`SOUND`, each over its typical
distance, averaged), u is the share of random pairs of passages that are nearer (`Material.unlike`). The drums, the bass and the
tune are compared with what the harmony plays meanwhile; the harmony with what it has just played; in a handover the next song
with the one it comes in over. Songs are heard whole there, not only the part that is taken.

**More lanes** (`mix_more`). Below the first four there can be others, each with a role: `parts_added` says when they play and what they listen to. The first four
are what they were without them.

**Tuning.** Records are not all tuned alike: a piece is also moved by the difference, a fraction of a semitone.

**Levels.** In a patchwork a piece is made as loud as the part it stands for was in the starting song (`_as_loud_as`). It is raised by
no more than `RAISED`, since what the separation left of the others would come up with it, and lowered as far as it takes: with a
limit there too, a loud record stuck out beside a soft starting song. A part that the starting song hardly has must not
silence the others, so none is brought lower than `FAINT` under what is usual for it. Nobody in the starting song stands for an added lane: each of its
pieces is as loud beside that song as its player usually is beside the own one. In a handover a whole song has one gain.

**Wishes** (M57). One can ask a patchwork for a key, a tempo, for more or fewer notes, for who plays and how loud, from a moment on: marks,
each on its bar (`wishes`). What that adds to the worth of a piece, and where pieces have to end for it, `parts_wishes` says. A tune that is
asked of an instrument may bring its harmony along: then the harmony's piece is one in which that instrument leads its song, and the
lane of the tune rests, as the solo is in it. A walk that is planned can go by other wishes from some moment on (`PartsWalk.again`): what
they do not change stays, piece by piece. A section that comes back is planned from its first time (`parts_returns`).

A walk grows while it plays (`PartsWalk.more`) and is the same however it is grown; the same seed gives the same walk.
How it was tried: New ideas §13.10 and §13.19. No Qt.
"""

from __future__ import annotations

import bisect
import copy
import dataclasses
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

import numpy as np
from numba import njit

from .analysis.alike import PARTS_OF_A_BEAT, rolls
from .analysis.harmony import N_CHORDS, Chords
from .analysis.held import held
from .analysis.in_time import strikes
from .analysis.note_fit import fits, moved, played
from .analysis.parts import FLOOR, PLAYS, STEP, over_beats, relative_db, song_power
from .analysis.parts import label as source_label
from .analysis.same_chords import _weights
from .blocks import Blocks
from .config import FeatureConfig
from .features.part_notes import PITCHED, drum_hits, leaders, part_classes, part_leader, pitched
from .lanes import ADDED, FOUR, Lane, band_of, lane_names, lanes_of, others_may
from .notes.rules import that_count
from .parts import PARTS
from .parts.instruments import INSTRUMENTS
from .parts.voices import LEAD_VOICE, SINGERS
from .parts_added import hears, join, keeps_time, lately, waits_for
from .parts_choice import KEY_COST, ByKey, Choice, Extra, Offer, both, times, together, turned
from .parts_draft import INTO, NOWHERE, Price, ahead_of, as_it_fits, best_end, lengths
from .parts_returns import comes_back, due
from .parts_start import best_start
from .parts_wishes import CHORDS_WORTH, IN_KEY, Did, Guide, Told, older, over, who_is_missing
from .shadow import Piece, ShadowPlan, _meta
from .walk import WalkOptions, finder, pick, recipe_options, song_data
from .walk import to_recipe as walk_recipe
from .song_level import SongLevel
from .wishes import Like, Wishes
from .wishes import from_data as wishes_from

FORMS = ("patchwork", "handover")
BAR = 4                     # beats: the only bars mixed
SURE = 0.7                  # how sure a bar's first beat must be for a piece to start there
STRETCH_COST = 0.05         # what a beat 12 % longer or shorter takes from the agreement
NOTES = 0.25                # patchwork: what the fit of the notes (−1 to 1) weighs beside the agreement of the chords
GROOVE_COST = 0.6           # patchwork: what a typical difference in groove costs the drums
EDGE_COST = 0.006           # what each dB of the voice where it is cut costs it, above `EDGE_QUIET`
EDGE_QUIET = -40.0
TEMPERATURE = 0.03          # variety: picks this much worse than the best are some three times rarer
RAISED = 10.0               # dB a part is made louder at the most, to match the start's; it is made quieter as far as it takes
SONG_RAISED = 14.0          # the same for a whole song (handover)
FAINT = 10.0                # patchwork: dB under what is usual for a part that the others are brought down to, however soft the start's
LEADS = 0.5                 # patchwork: the share of a piece's beats in which an instrument must lead its song to carry the tune
SOUND = ("spectrum", "timbre", "register", "dynamics", "percussion", "modulation")      # the blocks that tell whether sounds are alike
PAIRS = 20_000              # random pairs of passages of four bars: how unlike two may sound
SOLID = {"drums": (0.9, -26.0), "bass": (0.9, -26.0), "rest": (0.9, -22.0)}     # what a song needs to be handed over to, as `Lane.needs`; it need not sing
LOOK = 8                    # patchwork: the rest's best next pieces, looked at for the company they would find
LOOK_FOR = 40               # so many if an instrument is asked for the tune: few places have one, and most of them fit nowhere
DULL_COST = 0.1             # what a piece on a single chord costs the rest, as anything would agree with it; less with more,
                            # and nothing from the mean of the songs on (`Material.usual`)
BARE_COST = 0.1             # what a piece without a note of its chords costs the harmony, once instruments may carry it; less with more
HELD_COST = 0.1             # patchwork: what a cut costs, at either end, that breaks every note sounding there, beside its song's usual
FEW = 0.3                   # patchwork: what it is worth, if only few songs are wanted, that the walk has played a song already
COMPANY = 1.0               # what the agreement of that company weighs beside the rest's own
JOIN = 4                    # patchwork, the rest: beats played and beats due compared at a join
SHORTER = 0.1               # patchwork, the rest: what it costs a piece to be half as long as it was meant to be, to have the chords asked for
SHORTEST = 2 * BAR          # … and how short it may become
STAY = 0.25                 # … and what it is worth to such a piece that it is of the song that plays: few songs have them, and two take turns else
ON_TO = 2 * BAR             # patchwork, the rest: how much longer than it was meant to be a piece may play to end where a mark falls
COUNTED = 0.65              # the share of the beats of a place in which a part must play there for it to count in what is usual for the part
JUST_BEFORE = 0.02          # s: a note that starts so little before a beat belongs to it


class Unfit(ValueError):
    """The song a walk should start from cannot be mixed; the message says why."""


@dataclass
class PartPiece(Piece):
    """A piece of one part. `distance` and `join` are 1 − its agreement (NaN: nothing to agree with)."""
    lane: str = ""                      # its `Lane.key`
    on: int = 0                         # the walk's beat it starts on
    row: int = -1                       # its first beat (a row of the space)
    beats: int = 0
    up: int = 0                         # semitones it is moved up
    bend: float = 0.0                   # what its pitch is moved by in all, the tuning included
    marks: tuple[float, ...] = ()       # its beats in its song (s), and where the last ends: laid on the walk's beats,
    laid: tuple[float, ...] = ()        # which come so long (s) after its start; none: evenly over its length
    source: str = ""                    # the part or the instrument of its song that plays: at first the lane's own part
    turn: tuple[tuple[float, float], ...] = ()      # beside `gain_db`, how much louder (dB) it is so long (s) after its start: from point to point
    of: int = -1                        # it comes back with its section: the walk's beat at which it was, or what it is like; −1: it does not
    like: float = float("nan")          # and how much alike the notes are (`Choice.like`)

    def __post_init__(self):
        self.source = self.source or self.lane

    def louder(self, after: np.ndarray) -> np.ndarray:
        """How much louder (dB) than `gain_db` it is so long (s) after its start (`turn`)."""
        at, db = np.array(self.turn or ((0.0, 0.0),)).T
        return np.interp(after, at, db)


def doubled(a: str, b: str) -> bool:
    """Whether two parts or instruments of one song hold the same sound: the instruments are in its rest too, and the lead and the backing voices in its
    voice."""
    return a == b or any(x == whole and y in inside for x, y in ((a, b), (b, a)) for whole, inside in (("rest", INSTRUMENTS), ("voice", SINGERS)))


@dataclass
class PartsPlan:
    """What a walk plays: a plan for each lane, from top to bottom, all on the walk's own time."""
    lanes: dict[str, ShadowPlan]
    beat: float = 0.5                   # s: a steady walk's; else the starting song's
    rests: dict[str, float] = field(default_factory=dict)       # how far (s) a lane that rests at its end is planned
    grid: list[float] | None = None     # when each beat starts (s), and where the last known ends; none: a steady beat
    ends: bool = False                  # it goes to the end that was asked for: whoever renders it need not fade it out
    wishes: Wishes = field(default_factory=Wishes)      # its length: the walk's own, if it has one
    told: tuple[Told, ...] = ()         # what came of their marks, as far as it is planned
    solos: tuple[tuple[float, float, str], ...] = ()    # where the harmony holds the tune: (from s, to s, the instrument that leads)
    did: Did | None = None              # what the walk does there, asked or not

    def when(self, beat):
        """The time (s) at which a beat of the walk starts, or several (an array)."""
        if self.grid is None:
            return beat * self.beat
        return self.grid[beat] if isinstance(beat, (int, np.integer)) else np.asarray(self.grid)[beat]

    def beat_at(self, t: float) -> int:
        """The beat that starts nearest to a time (s)."""
        if self.grid is None:
            return int(round(t / self.beat))
        k = bisect.bisect_left(self.grid, t)
        return k if k == 0 or (k < len(self.grid) and self.grid[k] - t < t - self.grid[k - 1]) else k - 1

    def bar_at(self, t: float) -> int:
        """The first beat of the bar that starts nearest to a time (s), as far as beats are known."""
        return int(self.beat_at(t) / BAR + 0.5) * BAR

    def laid(self, on: int, beats: int) -> tuple[float, ...]:
        """`PartPiece.laid` of a piece of so many beats from the walk's beat `on`."""
        return () if self.grid is None else tuple(t - self.grid[on] for t in self.grid[on:on + beats + 1])

    @property
    def track_id(self) -> int:
        return self.lanes["rest"].track_id

    @property
    def options(self) -> WalkOptions:
        """What it was made with."""
        return cast(WalkOptions, self.lanes["rest"].options)

    @property
    def kinds(self) -> dict[str, Lane]:
        """What each of its lanes does."""
        return lanes_of(self.options)

    @property
    def band(self) -> dict[str, tuple[str, ...]]:
        """Who may play in its lanes, where nobody else is asked for."""
        return band_of(self.options)

    @property
    def names(self) -> dict[str, str]:
        """What its lanes are called."""
        return lane_names(self.options, self.wishes)

    @property
    def pieces(self) -> list[PartPiece]:
        """Every lane's pieces, as they start."""
        return sorted((p for lane in self.lanes.values() for p in lane.pieces), key=lambda p: p.at)     # (of one moment: as the lanes)

    @property
    def length(self) -> float:
        """How far (s) every lane is planned."""
        return min(self.end(lane) for lane in self.lanes)

    def end(self, lane: str) -> float:
        last = self.lanes[lane].pieces[-1:]
        return max([self.rests.get(lane, 0.0), *(p.at + p.length for p in last)])

    @property
    def fades(self) -> tuple[float, float] | None:
        """From when to when (s) its end fades; none: not, or not yet known."""
        pieces = [p for p in self.pieces if p.fade[1] > 0]
        if not pieces:
            return None
        bars = max(0, self.options.mix_fade)
        return max(min(p.at for p in pieces), float(self.when(max(0, self.beat_at(self.length) - bars * BAR)))), self.length

    def songs(self) -> set[int]:
        return set().union(*(lane.songs() for lane in self.lanes.values()))

    def extend(self, pieces: Iterable[PartPiece]) -> None:
        for p in pieces:
            self.lanes[p.lane].extend([p])

    def change(self, old: PartPiece, new: PartPiece | None = None) -> bool:
        """Another piece in the place of one, or none: its lane rests there. False if the piece is not in the walk (any more).
        The lane becomes another plan, as the one there was may be playing."""
        lane = self.lanes[old.lane]
        if not any(p is old for p in lane.pieces):
            return False
        self.rests[old.lane] = self.end(old.lane)
        pieces = [new if p is old else p for p in lane.pieces]
        self.lanes[old.lane] = dataclasses.replace(lane, pieces=[p for p in pieces if p is not None])
        return True

    def sounding(self, t: float) -> dict[str, PartPiece]:
        """What each lane plays at time t."""
        found = {key: lane.piece_at(t) for key, lane in self.lanes.items()}
        return {key: p for key, p in found.items() if p is not None}


@dataclass
class Material:
    """What is known of every beat of a space (rows as the space's) for mixing its songs' parts."""
    offsets: np.ndarray                 # (songs + 1,)
    track_ids: np.ndarray
    times: np.ndarray                   # s
    durations: np.ndarray
    audible: np.ndarray                 # bool
    chances: np.ndarray                 # (beats, 25) of the chords
    place: np.ndarray                   # in its bar
    group: np.ndarray                   # the bar's beats
    sure: np.ndarray
    level: dict[str, np.ndarray]        # part, or instrument of some song -> (beats,) dB beside its song
    edge: dict[str, np.ndarray]         # the voice, or an instrument -> (beats,) its dB at the beat's start
    groove: np.ndarray                  # (beats, d) in typical distances
    loud: np.ndarray                    # (songs,) dB
    tuning: np.ndarray                  # (songs,) semitones away from A = 440 Hz
    ready: np.ndarray                   # (songs,) separated, its chords known
    titles: list = field(default_factory=list)      # (artist, title without its version): two versions count as one song
    notes: dict[str, np.ndarray] = field(default_factory=dict)      # source -> (beats, 12) `note_fit.classes`; without: chords only
    leads: dict[str, np.ndarray] = field(default_factory=dict)      # instrument -> (beats,) whether it leads its song
    sound: list[tuple[np.ndarray, float]] = field(default_factory=list)     # of each block in `SOUND`: (beats, d), its typical distance
    held: dict[str, np.ndarray] = field(default_factory=dict)       # source -> (beats, 2) `held.held`; 0 in songs whose notes were not heard
    begins: dict[str, np.ndarray] = field(default_factory=dict)     # source -> (beats,) how many notes, or hits, begin; NaN: not known
    rolls: dict[str, np.ndarray] = field(default_factory=dict)      # source -> (beats, 4) `alike.rolls`; without: by the beat, from `notes`
    strikes: dict[str, np.ndarray] = field(default_factory=dict)    # source -> (beats,) where its notes start (`in_time.strikes`); 0 in songs whose were not heard
    turns: np.ndarray | None = None     # (beats,) 2 where a section of its song begins, 1 a phrase, 0 else (`begins_what`); None: not known

    def __post_init__(self):
        n = len(self.times)
        self._sums: dict[tuple[str, str], np.ndarray] = {}
        self._bits: dict[str, np.ndarray] = {}
        self._usually_broken: dict[str, np.ndarray] = {}            # source -> (songs,)
        self._usually_begin: dict[str, np.ndarray] = {}             # source -> notes a beat of its places, sorted
        self.song = np.repeat(np.arange(len(self.track_ids)), np.diff(self.offsets))
        self.chord = self.chances.argmax(1).astype(np.int64)
        self.ends = np.append(self.times[1:], 0.0)                  # where each beat ends: at the next, or by its length
        last = np.asarray(self.offsets[1:], int) - 1
        last = last[last >= 0]
        self.ends[last] = self.times[last] + self.durations[last]
        self.first = (self.place == 0) & (self.group == BAR) & (self.sure > SURE) & self.audible & self.ready[self.song]
        self._quiet = np.concatenate([[0], np.cumsum(~self.audible)])
        change = np.concatenate([[0], np.cumsum(np.diff(self.chord) != 0)]) if n else np.zeros(0, int)
        self._changes = change                                      # changes of chord up to each beat
        known = self.ready[self.song] & self.audible
        self.usual = max(16 * float(np.diff(change)[known[1:]].mean()), 1.0) if known[1:].any() else 1.0    # in 16 beats
        self._windows: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.groove = np.asarray(self.groove, np.float32).reshape(n, -1)
        if not self.titles:
            self.titles = [("", f"#{t}") for t in self.track_ids]
        # The same number for the versions of a song (by one artist).
        names: dict = {}
        self.name = np.array([names.setdefault(tuple(t), len(names)) for t in self.titles], int)

    def windows(self, n: int, late: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The rows where a piece of n beats may start, and the mean beat of each such piece. `late`: so many beats after the first of a bar."""
        if (n, late) in self._windows:
            return self._windows[n, late]
        bar = np.flatnonzero(self.first)
        s = bar + late
        s = s[s + n <= self.offsets[self.song[bar] + 1]]
        s = s[self._quiet[s + n] == self._quiet[s]]
        found = s, (self.ends[s + n - 1] - self.times[s]) / n
        if not late and n % BAR == 0:                           # (of the others there are too many to keep)
            self._windows[n, late] = found
        return found

    def turn(self, s: np.ndarray) -> np.ndarray:
        """What begins at each of the beats s, and ends before it: 2 a section, 1 a phrase, 0 nothing."""
        return np.zeros(len(s), np.int8) if self.turns is None else np.append(self.turns, 2)[s]

    def _mean(self, what: str, source: str, s: np.ndarray, n: int) -> np.ndarray:
        """The mean of something of a source over the n beats from each of s, from running sums made when first asked for."""
        if (what, source) not in self._sums:
            v = {"leads": lambda: self.leads[source], "plays": lambda: self.level[source] > PLAYS, "level": lambda: self.level[source],
                 "holds": lambda: chord_tones(self.notes[source], self.chord), "begins": lambda: np.nan_to_num(self.begins[source]),
                 "power": lambda: sum(10 ** (self.level[part] / 10) for part in PARTS)}[what]()
            self._sums[what, source] = np.concatenate([[0], np.cumsum(v, dtype=np.float64 if v.dtype.kind == "f" else np.int32)])
        upto = self._sums[what, source]
        return (upto[s + n] - upto[s]) / n

    def plays(self, s: np.ndarray, n: int, source: str) -> np.ndarray:
        """The share of the n beats from each of s in which a part or an instrument plays."""
        return self._mean("plays", source, s, n)

    def mean_level(self, s: np.ndarray, n: int, source: str) -> np.ndarray:
        return self._mean("level", source, s, n)

    def leading(self, s: np.ndarray, n: int, source: str) -> np.ndarray:
        """The share of them in which an instrument leads its song."""
        return self._mean("leads", source, s, n) if source in self.leads else np.zeros(len(s))

    def holds(self, s: np.ndarray, n: int, source: str) -> np.ndarray:
        """How much of its song's chords a source plays by itself in them, 0–1."""
        return self._mean("holds", source, s, n) if source in self.notes else np.zeros(len(s))

    def broken(self, s: np.ndarray, n: int, source: str) -> np.ndarray:
        """How much more of what a source sounds is broken by cuts at the start and at the end of the n beats from each of s, a share for
        each, than by cuts at the bars of its song on the whole."""
        if source not in self.held:
            return np.zeros(len(s))
        if source not in self._usually_broken:
            rows = self.windows(BAR)[0]
            song, songs = self.song[rows], len(self.track_ids)
            total = [np.bincount(song, self.held[source][at, k], songs) for k, at in ((0, rows), (1, rows + BAR - 1))]
            self._usually_broken[source] = sum(total) / np.maximum(np.bincount(song, minlength=songs), 1)
        cut = self.held[source]
        return cut[s, 0] + cut[s + n - 1, 1] - self._usually_broken[source][self.song[s]]

    def busy(self, s: np.ndarray, n: int, source: str) -> np.ndarray:
        """0–1 for the n beats from each of s: the share of the places where a source plays in which it begins fewer notes than here (the
        drums: hits); 0.5 where they are not known."""
        if source not in self.begins:
            return np.full(len(s), 0.5)
        if source not in self._usually_begin:
            rows = self.windows(4 * BAR)[0]
            rows = rows[np.isfinite(self.begins[source][rows]) & (self.plays(rows, 4 * BAR, source) >= COUNTED)]
            self._usually_begin[source] = np.sort(self._mean("begins", source, rows, 4 * BAR))
        usual, here = self._usually_begin[source], self._mean("begins", source, s, n)
        return np.where(np.isfinite(self.begins[source][s]), np.searchsorted(usual, here) / max(len(usual), 1), 0.5)

    def swell(self, s: np.ndarray, n: int) -> np.ndarray:
        """How much louder (dB) than its song the n beats from each of s are."""
        return 10 * np.log10(np.maximum(self._mean("power", "", s, n), 1e-6))

    @cached_property
    def _in_keys(self) -> np.ndarray:
        return np.concatenate([np.zeros((1, 12)), np.cumsum(self.chances @ IN_KEY, axis=0, dtype=np.float64)])

    def in_key(self, s: np.ndarray, n: int, key: int) -> np.ndarray:
        """0–1 for the n beats from each of s: the share of the chords that belong to a major key (0–11) or its relative minor."""
        return (self._in_keys[s + n, key % 12] - self._in_keys[s, key % 12]) / n

    def keys(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(passages, 12) the same for each key of those from the beats a to the beats b."""
        return (self._in_keys[b] - self._in_keys[a]) / np.maximum(b - a, 1)[:, None]

    def sounding_notes(self, source: str) -> np.ndarray:
        """(beats,) which notes a source plays (`note_fit.played`); none if they are not known."""
        if source not in self._bits:
            self._bits[source] = played(self.notes[source]) if source in self.notes else np.zeros(len(self.times), np.int64)
        return self._bits[source]

    def roll(self, source: str) -> np.ndarray:
        """(beats, parts of a beat) which notes a source plays when (`alike.rolls`)."""
        if source not in self.rolls:
            self.rolls[source] = by_the_beat(self.notes[source] if source in self.notes else np.zeros((len(self.times), 12), np.uint8))
        return self.rolls[source]

    def groove_apart(self, row: int, s: np.ndarray, n: int) -> np.ndarray:
        """How far the groove of the n beats from each of s is from that of those from `row`, beat by beat, in typical distances."""
        return np.mean([np.linalg.norm(self.groove[s + k] - self.groove[row + k], axis=1) for k in range(n)], axis=0)

    def dull(self, s: np.ndarray, n: int) -> np.ndarray:
        """0–1 for the n beats from each of s: 1 on a single chord, 0 where it changes as often as in most music."""
        return np.maximum(0, 1 - (self._changes[s + n - 1] - self._changes[s]) * 16 / n / self.usual)

    def _apart(self, s: np.ndarray, n: int, middle: list[np.ndarray]) -> np.ndarray:
        """The distance of the n beats from each of s, on the whole, to a point in each block (or to one of each's own)."""
        total = np.zeros(len(s), np.float32)
        for (x, scale), point in zip(self.sound, middle):
            _add_distance(x, s, n, np.atleast_2d(point).astype(np.float32), np.float32(1 / scale / len(self.sound)), total)
        return total

    @cached_property
    def _usually_apart(self) -> np.ndarray:
        """The distances of random pairs of passages, sorted."""
        n, (s, _) = 4 * BAR, self.windows(4 * BAR)
        if not len(s):
            return np.zeros(1, np.float32)
        a, b = np.random.default_rng(1).choice(s, (2, PAIRS))
        return np.sort(self._apart(a, n, [_means(x, b, n) for x, _ in self.sound]))

    def unlike(self, s: np.ndarray, n: int, rows: np.ndarray) -> np.ndarray:
        """0–1 for the n beats from each of s: the share of random pairs of passages that sound more alike than these and `rows`."""
        d = self._apart(s, n, [x[rows].mean(0) for x, _ in self.sound])
        return np.searchsorted(self._usually_apart, d) / len(self._usually_apart)

    @cached_property
    def usual_db(self) -> dict[str, float]:
        """How loud (dB beside its song) each part, and each instrument, is where it plays, in the median."""
        found = {part: level[self.audible & (level > PLAYS)] for part, level in self.level.items()}
        return {part: float(np.median(v)) if len(v) else 0.0 for part, v in found.items()}

    def part_db(self, row: int, n: int, source: str) -> float:
        """How loud (dB) a part or an instrument is while it plays in the n beats from `row`; NaN if it does not."""
        i = self.song[row]
        v = self.level[source][row:row + n]
        v = v[v > PLAYS]
        return float(10 * np.log10(np.mean(10 ** (v / 10))) + self.loud[i]) if len(v) else float("nan")

    def songs(self, pool: Iterable[int] | None = None) -> np.ndarray:
        """(songs,) those that have a place for a piece of four bars (in the pool)."""
        ok = np.zeros(len(self.track_ids), bool)
        ok[self.song[self.windows(4 * BAR)[0]]] = True
        return ok if pool is None else ok & np.isin(self.track_ids, [int(t) for t in pool])


def read_material(emb, tracks: Mapping[int, object], chords: Mapping[int, tuple[np.ndarray, Chords]], parts, bars,
                  blocks: Blocks, tuning: Mapping[int, float], cfg: FeatureConfig) -> Material:
    """The material of a space: `chords` as `ChordBook.songs` gives them, `parts` the `PartsStore`, `bars` as
    `Walker.bars`, `blocks` the space's (`Project.walk_blocks`), `cfg` the analysis whose beats the notes of the parts follow.
    A song whose notes have not been read is judged by its chords alone."""
    n = int(emb.offsets[-1])
    chances = np.zeros((n, N_CHORDS), np.float32)
    level = {part: np.full(n, FLOOR, np.float32) for part in PARTS}
    edge = {"voice": np.full(n, FLOOR, np.float32)}
    notes, leads = {part: np.zeros((n, 12), np.uint8) for part in PITCHED}, {}
    cuts: dict[str, np.ndarray] = {}
    begins: dict[str, np.ndarray] = {}
    sounds: dict[str, np.ndarray] = {}
    struck: dict[str, np.ndarray] = {}
    loud, ready = np.zeros(len(emb.track_ids)), np.zeros(len(emb.track_ids), bool)

    def put(into: dict[str, np.ndarray], source: str, rows: slice, values: np.ndarray, missing: float = 0) -> None:
        if source not in into:                          # the first song that has this instrument
            shape = n, *values.shape[1:]
            into[source] = np.full(shape, missing, values.dtype) if missing else np.zeros(shape, values.dtype)
        into[source][rows] = values

    def read(tid: int):
        """The levels of a song's parts, instruments and two voices, their names and notes, who leads, and its hits; None if it is not separated."""
        beats = len(range(n)[emb.rows(tid)])
        try:
            levels, own, singers = parts.levels(tid), parts.instruments(tid), parts.voices(tid)
            more = [parts.instrument_levels(tid)] if own else []
            if more or singers:
                levels = np.concatenate([levels[:-1], *more, *([parts.voice_levels(tid)] if singers else []), levels[-1:]])
            classes = part_classes(parts, tid, cfg, beats, pitched(parts, tid))
            if classes and singers:
                classes |= part_classes(parts, tid, cfg, beats, singers) or {}
            return (*PARTS, *own, *singers), levels, classes, leaders(parts, tid), part_leader(parts, tid, cfg, beats), drum_hits(parts, tid, cfg, beats)
        except (OSError, ValueError):                   # removed meanwhile, or damaged
            return None

    with ThreadPoolExecutor(4) as pool:                 # (most of it is unpacking files, which runs side by side)
        found = pool.map(read, [int(t) for t in emb.track_ids])
        for i, (tid, song_parts) in enumerate(zip(emb.track_ids, found)):
            rows, song = emb.rows(int(tid)), chords.get(int(tid))
            if song_parts is None or song is None or len(song[1].chances) != rows.stop - rows.start or rows.stop == rows.start:
                continue
            names, levels, classes, can_lead, leader, hits = song_parts
            power = song_power(levels)
            if not power > 0:
                continue
            times = np.asarray(emb.times[rows], float)
            chances[rows], ready[i], loud[i] = song[1].chances, True, 10 * np.log10(power)
            at = np.clip(np.round(times / STEP).astype(int), 0, levels.shape[1] - 1)      # 0.1 s to either side
            edges = relative_db((levels[:-1, at] + levels[:-1, np.maximum(at - 1, 0)]) / 2, power)
            for name, whole, start in zip(names, over_beats(levels, times, emb.durations[rows]), edges):
                if name in PARTS or name in INSTRUMENTS or name in SINGERS:
                    put(level, name, rows, whole, FLOOR)
                if name in FOUR["voice"].sources or name in SINGERS:
                    put(edge, name, rows, start, FLOOR)
            for name, v in (classes or {}).items():
                put(notes, name, rows, v)
                put(sounds, name, rows, by_the_beat(v))
            for k, name in enumerate(can_lead):
                if leader is not None and name in INSTRUMENTS:
                    put(leads, name, rows, leader == k)
            if hits is not None:                        # beside the song's strongest: a soft one counts for less
                put(begins, "drums", rows, np.minimum(hits / max(np.percentile(hits, 99), 1e-6), 1).sum((1, 2), dtype=np.float32), np.nan)
    for tid in emb.track_ids[ready].tolist():           # (not in the pool: files as small as these are read faster one by one)
        rows = emb.rows(tid)
        times = np.asarray(emb.times[rows], float)
        for name, found in parts.all_played(tid, [name for name in (*pitched(parts, tid), *parts.voices(tid)) if name != "percussion"]).items():
            count, ends = that_count(name, found), np.append(times[1:], times[-1] + emb.durations[rows][-1])
            put(cuts, name, rows, held(count, times, ends))
            put(sounds, name, rows, rolls(count, times, ends))
            at = np.searchsorted(times, count[:, 0] + JUST_BEFORE, "right") - 1
            put(begins, name, rows, np.bincount(at[at >= 0], minlength=len(times)).astype(np.float32), np.nan)
            put(struck, name, rows, strikes(count[:, 0], times, ends))
        if not parts.voices(tid):                           # who sings alone is the lead
            for what, missing in ((level, FLOOR), (edge, FLOOR), (begins, np.nan), (notes, 0), (cuts, 0), (sounds, 0), (struck, 0)):
                if "voice" in what:
                    put(what, LEAD_VOICE, rows, what["voice"][rows], missing)
    place, group, sure = bars
    titles = [_meta(tracks[int(t)]) if int(t) in tracks else ("", f"#{t}") for t in emb.track_ids]
    return Material(np.asarray(emb.offsets, int), np.asarray(emb.track_ids), np.asarray(emb.times, float),
                    np.asarray(emb.durations, float), ~np.asarray(emb.silent, bool), chances, place, group, sure, level, edge,
                    blocks.parts["percussion"] / np.float32(blocks.scale["percussion"]), loud,
                    np.array([float(tuning.get(int(t), 0.0) or 0.0) for t in emb.track_ids]), ready, titles, notes, leads,
                    [blocks.judged_on(block) for block in SOUND], cuts, begins, sounds, struck, begins_what(emb))


def begins_what(emb) -> np.ndarray | None:
    """`Material.turns`, from the form of each song that a space keeps (`structure`); None if it has none."""
    if emb.parts is None or emb.phrases is None:
        return None
    first = np.zeros(int(emb.offsets[-1]), bool)
    first[np.asarray(emb.offsets[:-1], int)[np.diff(emb.offsets) > 0]] = True
    section, phrase = (first | np.r_[True, np.diff(x) != 0][:len(first)] for x in (np.asarray(emb.parts, int), np.asarray(emb.phrases, int)))
    return np.where(section, 2, phrase).astype(np.int8)


def by_the_beat(notes: np.ndarray) -> np.ndarray:
    """`alike.rolls` where only the notes of whole beats are known (`note_fit.classes`)."""
    return np.repeat(played(notes).astype(np.uint16)[:, None], PARTS_OF_A_BEAT, 1)


def chord_tones(notes: np.ndarray, chord: np.ndarray) -> np.ndarray:
    """(beats,) the share of the three notes of each beat's chord (0–11 major, 12–23 minor, 24 none) that is among these
    `note_fit.classes`."""
    beat, third = np.arange(len(chord)), np.where(chord >= 12, 3, 4)
    return sum((notes[beat, (chord + step) % 12] > 0).astype(np.float32) for step in (0, third, 7)) / 3 * (chord < 24)


@njit(cache=True, nogil=True)
def _means(x, starts, n):
    """(starts, d): the mean of the n rows of x from each start."""
    out = np.zeros((len(starts), x.shape[1]), np.float32)
    for i in range(len(starts)):
        for k in range(starts[i], starts[i] + n):
            for j in range(x.shape[1]):
                out[i, j] += x[k, j]
        for j in range(x.shape[1]):
            out[i, j] /= n
    return out


@njit(cache=True, nogil=True)
def _add_distance(x, starts, n, points, weight, total):
    """Adds `weight` times the distance of the mean of the n rows of x from each start to its point (or to the only one)."""
    mean = np.zeros(x.shape[1], np.float32)
    for i in range(len(starts)):
        mean[:] = 0
        for k in range(starts[i], starts[i] + n):
            for j in range(len(mean)):
                mean[j] += x[k, j]
        point, d = points[i if len(points) > 1 else 0], np.float32(0)
        for j in range(len(mean)):
            d += (mean[j] / n - point[j]) ** 2
        total[i] += weight * np.sqrt(d)


@njit(cache=True, nogil=True)
def _agree(chances, starts, weights, sounding, own, out):
    """The agreement of the sounding chances (beats, 25), whose beats weigh `own`, with the passage at each start."""
    for i in range(len(starts)):
        a, x, y = starts[i], np.float32(0), np.float32(0)
        for b in range(len(sounding)):
            same = np.float32(0)
            for c in range(sounding.shape[1]):
                same += chances[a + b, c] * sounding[b, c]
            x += own[b] * same
            y += weights[i, b] * same
        out[i] = min(x, y)


def _but_for(like: Like | None, m: Material, pool: np.ndarray) -> np.ndarray:
    """The songs (songs,) there are to choose from, without the one that the walk is to be like, and its other versions."""
    mine = m.name[m.track_ids == like.track_id] if like else np.zeros(0, int)
    return pool & (m.name != mine[0]) if len(mine) else pool


def _row_of(like: Like, m: Material) -> int:
    """The beat of the song at which the walk begins."""
    found = np.flatnonzero(m.track_ids == like.track_id)
    if not len(found):
        raise Unfit("the song that it is to be like, and that is to play itself, is not among these")
    a, b = int(m.offsets[found[0]]), int(m.offsets[found[0] + 1])
    if not m.ready[found[0]]:
        raise Unfit("the song that it is to be like is not separated into parts")
    return min(a + int(np.searchsorted(m.times[a:b], like.start - JUST_BEFORE)), b - 1)


def _plays_well(m: Material, s: np.ndarray, n: int, source: str, share: float, level: float) -> np.ndarray:
    """Whether a source plays in enough of the n beats from each of s, and loud enough."""
    return (m.plays(s, n, source) >= share) & (m.mean_level(s, n, source) >= level)


def can_carry(m: Material, s: np.ndarray, n: int, lane: Lane, source: str) -> np.ndarray:
    """Whether a source can do a lane's work in the n beats from each of s: it plays there and, an instrument with the tune, leads."""
    ok = _plays_well(m, s, n, source, *lane.needs)
    return ok & (m.leading(s, n, source) >= LEADS) if lane.tune and source in INSTRUMENTS else ok


def of_all(worth: ByKey | None, offers: list[Offer]) -> Callable[[int], np.ndarray] | None:
    """What all pieces on offer are worth, one after another, if they are moved by so many semitones."""
    return None if worth is None else lambda up: np.concatenate([worth(x.source, x.rows, up) for x in offers])


def once(worth: ByKey) -> ByKey:
    """What counts as it is, for `_best_key`, where notes count `NOTES` times."""
    return lambda source, rows, up: worth(source, rows, up) / NOTES


class PartsWalk:
    """A walk in progress. `plan` is what it plays so far; `more` goes on.

    Of the options (`WalkOptions`): `mix` the form, `piece` how long a part (patchwork) or a song (handover) stays, or `mix_beats` if it is
    given in beats, rounded to bars; in a patchwork the rest and the drums stay twice as long; it is the mean if pieces are as long as they fit (`mix_fit`). `mix_keys` the most semitones a piece is moved,
    `mix_stretch` the most its beat may differ from the walk's there, and the walk's from one song of the harmony to the next;
    `mix_steady` and `mix_beat` the tempo; `mix_alike` how much it counts that sounds are alike; `no_repeat` how many of the last
    pieces' songs are left out, `variety`, `seed`; and in a patchwork who plays (`band_of`), `mix_finish` whether held notes are spared
    and `mix_few` how much the walk keeps to the songs it has played. The others are not used. With `seconds` the walk ends there, at the nearest bar, every
    lane together, faded over its last `mix_fade` bars. A patchwork goes by `wishes` too (`parts_wishes`)."""

    def __init__(self, material: Material, row: int, options: WalkOptions, pool: Iterable[int] | None = None,
                 seconds: float | None = None, wishes: Wishes | None = None, up: int = 0):
        """From the beat at `row`; in a patchwork the starting song may be moved up by some semitones."""
        if options.mix not in FORMS:
            raise ValueError(f"unknown form '{options.mix}'")
        m = self.material = material
        self.lanes, self.band = lanes_of(options), band_of(options)
        self.options, self.rng = options, np.random.default_rng(options.seed)
        wishes = wishes if wishes is not None and options.mix == "patchwork" else Wishes()
        like, self.given = wishes.like, pool
        self.pool = _but_for(like, m, m.songs(pool))
        self.own = like.keep if like else ()                    # the lanes that the song it is like plays itself, from here on
        if like and self.own:
            row = _row_of(like, m)
        song = m.song[int(row)]
        self.follows = not (options.mix_steady or self.own)     # the beats are those of the harmony's song
        given = max(options.mix_beat, 0.0) if options.mix_steady and not self.own else 0.0
        beat = given or float(np.median(m.durations[m.offsets[song]:m.offsets[song + 1]]))
        self.unit = max(BAR, int(round((options.mix_beats or options.piece / beat) / BAR)) * BAR)           # a piece's beats
        self.price = Price()                                    # patchwork: what a change costs, if pieces are as long as they fit
        self.change = min(self.unit, 4 * BAR)                   # handover: the beats a change takes
        self.up = 0 if self.own or options.mix != "patchwork" else up
        self.row = row = int(row) if self.own else self._start_row(int(row))
        heard = np.append(m.audible[row:m.offsets[song + 1]], False)
        # The beats it could play on: to where it falls silent; or, if it plays some lanes itself, to the last one that is heard: a pause is part of it.
        self.run = int(np.flatnonzero(heard).max(initial=-1)) + 1 if self.own else int(np.argmin(heard))
        if self.own and self.run < BAR:
            raise Unfit("the song that it is to be like, and that is to play itself, has no whole bar left where it starts")
        some = min(self.run, 8 * BAR)
        own = float(m.ends[row + some - 1] - m.times[row]) / some
        beat = given or own
        self.beats = self._beats_of(np.arange(row, row + self.run // BAR * BAR)) if self.own else np.zeros(0)       # where the walk has its beats
        self.seconds = min(seconds or np.inf, float(self.beats.sum())) if self.own else seconds
        self.ends = dict.fromkeys(self.lanes, 0)                # the beats each lane is planned for
        self.limit: int | None = None                           # the beat the walk ends on, once it is known
        self.fading = 0                                         # and how many before it fade
        self.sounding = np.zeros((0, N_CHORDS), np.float32)     # the chords the rest plays (patchwork)
        self.playing = np.zeros(0, np.int64)                    # and its notes (`note_fit.played`)
        self.carried = np.zeros(0, np.int64)                    # and the rows it plays
        self.recent = [int(m.name[song])]
        self.played = {lane: np.zeros(len(m.times), bool) for lane in self.lanes}
        self.home: dict[str, set[int]] = {lane: set() for lane in self.lanes}       # patchwork: the songs (`name`) each lane has gone to,
        self.home["rest"].add(int(m.name[song]))                            # and the harmony's own, the starting one
        self.last: dict[str, PartPiece] = {}
        self.laid: list[PartPiece] = []                         # all it plays, also what `plan` has not been given yet,
        self.harmony: list[PartPiece] = []                      # and all of the harmony, also where nobody plays it
        self.apart: dict[str, np.random.Generator] = {          # the draw of each added lane: none of the first four goes by it
            lane: np.random.default_rng([options.seed, ADDED.index(lane)]) for lane, kind in self.lanes.items() if kind.role}
        self._late: deque[PartPiece] = deque(maxlen=(32 if self.apart else 8) * len(self.lanes))        # the last pieces of all lanes
        self.ended = False
        self._closing = False                                   # patchwork: the rest has nowhere to go; the others end with it
        self.level = SongLevel(m, row, row + len(self.beats)) if self.own else None          # how loud the song is that plays itself
        some = len(self.beats) or some
        self.reference = {key: self._as_loud_as(lane.part, row, some) for key, lane in self.lanes.items() if not lane.role}        # dB each lane is brought to
        tid = int(m.track_ids[song])
        self.guide = Guide(self, wishes)
        self.plan = PartsPlan({key: ShadowPlan(tid, options, crossfade=lane.fade) for key, lane in self.lanes.items()}, beat,
                              grid=[0.0] if self.follows or self.guide.makes_beats else None, wishes=self.guide.asked)
        if self.seconds is not None and not self.follows:
            self._end_steady(self.seconds)
        self._incoming: dict[str, tuple[int, int, int, float]] = {}     # handover: lane -> its (row, up, beat it enters, agreement)

    @classmethod
    def anywhere(cls, material: Material, options: WalkOptions, pool: Iterable[int] | None = None, seconds: float | None = None,
                 wishes: Wishes | None = None) -> PartsWalk:
        """A walk that starts where what is wished for its beginning is met best (`parts_start`)."""
        rows = material.windows(BAR)[0]
        rows = rows[_but_for(wishes.like if wishes is not None else None, material, material.songs(pool))[material.song[rows]]]
        if not len(rows):
            raise Unfit(f"there is no song to mix: {songs_lacking(material, pool)}")
        walk = cls(material, int(rows[0]), options, pool, seconds, wishes)
        found = None if walk.own else best_start(walk, int(walk.lanes["rest"].first * walk.unit / BAR) * BAR)
        return walk if found is None else cls(material, found[0], options, pool, seconds, wishes, found[1])

    def _as_loud_as(self, part: str, row: int, beats: int) -> float:
        """The level (dB) of a part in the starting song, whose first `beats` from `row` are heard; but no fainter than `FAINT` under what
        is usual, and the usual where it does not play."""
        m = self.material
        own, usual = m.part_db(row, beats, part), m.usual_db[part] + float(m.loud[m.song[row]])
        return usual if np.isnan(own) else max(own, usual - FAINT)

    def _start_row(self, row: int) -> int:
        """The first beat of the first sure bar from `row` on (or before it, near the song's end; before a
        handover, with room for one if there is any)."""
        m = self.material
        i = m.song[row]
        if not m.ready[i]:
            raise Unfit("the song it starts from is not separated into parts, or its chords are not known yet")
        s, _ = m.windows(BAR)
        s = s[m.song[s] == i]
        if not len(s):
            raise Unfit("the song it starts from has no clear bars of four beats")
        if self.options.mix == "handover":
            room = s[s + self._stays(True)[0] + self.change + BAR <= m.offsets[i + 1]]
            s = room if len(room) else s
        later = s[s >= row]
        return int(later[0] if len(later) else s[-1])

    # --- growing ----------------------------------------------------------------------------

    @property
    def short(self) -> bool:
        """Whether it ended before it should have: there was nowhere left to go."""
        return self.ended and (self.limit is None or min(self.ends.values()) < self.limit)

    @property
    def time(self) -> float:
        """How far (s) every lane is planned."""
        return self.plan.when(min(self.ends.values()))

    def more(self, seconds: float, cancelled: Callable[[], bool] | None = None, extend: bool = True) -> list[PartPiece]:
        """Plan at least `seconds` more and add the new pieces to `plan` (unless not `extend`: then whoever plays it
        does); returns them. A lane may be planned further than the others."""
        goal, new = self.time + seconds, []
        whole = self.seconds is not None and goal >= self.seconds - 1e-6        # (the bar it ends on may come a little later)
        step = self._patch if self.options.mix == "patchwork" else self._hand
        while not self.ended and (whole or self.time < goal - 1e-9):
            if cancelled is not None and cancelled():
                break
            new += step()
        if self.limit is not None and min(self.ends.values()) >= self.limit:
            self.ended = self.plan.ends = True
        self.judge()
        if extend:
            self.plan.extend(new)
        return new

    def judge(self) -> None:
        """What the walk does, as it is now, and what came of the wishes (`PartsPlan.told`)."""
        if self.options.mix == "patchwork":
            self.plan.did, self.plan.solos = self.guide.did(self.laid), self.guide.who_brings()
            self.plan.told = self.guide.tell(self.laid)

    def exchange(self, old: PartPiece, new: PartPiece | None = None) -> bool:
        """`PartsPlan.change`, and what that makes of the wishes."""
        if not self.plan.change(old, new):
            return False
        k = next(k for k, p in enumerate(self.laid) if p is old)
        self.laid[k:k + 1] = [] if new is None else [new]       # (in place: the walk may be growing meanwhile)
        self.judge()
        return True

    # --- other wishes -----------------------------------------------------------------------

    def again(self, wishes: Wishes, few: float | None = None) -> PartsWalk:
        """This walk by other wishes: another one, which has what these do not change, piece by piece, and plans the rest anew, there with
        another share of `mix_few` if one is given. This one stays as it is."""
        options = self.options if few is None else dataclasses.replace(self.options, mix_few=few)
        if wishes.keeps != self.plan.wishes.keeps:              # (another song plays itself, or other lanes of it, or none: nothing stays)
            return PartsWalk.anywhere(self.material, options, self.given, self.seconds, wishes)
        new = copy.copy(self)
        new.options = options
        new.rng, new.recent, new.last, new.ends = copy.deepcopy(self.rng), list(self.recent), dict(self.last), dict(self.ends)
        new.apart = copy.deepcopy(self.apart)
        new.home, new._late = {lane: set(names) for lane, names in self.home.items()}, deque(self._late, self._late.maxlen)
        new.laid, new.harmony, new.price = list(self.laid), list(self.harmony), Price(list(self.price.had))
        new.sounding, new.playing, new.carried = self.sounding.copy(), self.playing.copy(), self.carried.copy()
        new.played = {lane: rows.copy() for lane, rows in self.played.items()}
        new.plan = PartsPlan({lane: dataclasses.replace(plan, pieces=[], options=new.options) for lane, plan in self.plan.lanes.items()}, self.plan.beat,
                             dict(self.plan.rests), None if self.plan.grid is None else list(self.plan.grid))
        new._go_by(wishes, older(self.plan, over(wishes, self.seconds), self.ends))
        new.plan.extend(new.laid)
        return new

    def wish(self, wishes: Wishes) -> bool:
        """This walk goes on by other wishes, if they change nothing of what is planned; False if they do."""
        if older(self.plan, over(wishes, self.seconds), self.ends):
            return False
        self._go_by(wishes, {})
        return True

    @classmethod
    def saved(cls, plan: PartsPlan, material: Material, options: WalkOptions, pool: Iterable[int] | None = None) -> PartsWalk:
        """A walk read from a recipe, as one that can be planned again."""
        first = [p for p in plan.pieces if p.on == 0 and p.track_id == plan.track_id]
        row = first[0].row if first else None
        if row is None and plan.wishes.like and plan.wishes.like.keep:
            row = 0                                             # (it knows by itself where it starts)
        if row is None:
            raise Unfit("the song it starts with is not there")
        seconds = plan.wishes.length or (plan.length if plan.ends else None)
        w = cls(material, row, options, pool, seconds, plan.wishes, next((p.up for p in first if plan.kinds[p.lane].notes), 0))
        w.plan, w.laid = copied(plan), plan.pieces
        w.harmony = [p for p in w.laid if p.lane == "rest"]
        w.ends = {lane: plan.beat_at(plan.end(lane)) for lane in w.lanes}
        if plan.ends:
            w.limit, w.fading, w.ended = min(w.ends.values()), w.fade_out, True
        n = w.ends["rest"]
        w.sounding, w.playing, w.carried = np.zeros((n, N_CHORDS), np.float32), np.zeros(n, np.int64), np.full(n, w.row)
        w.sounding = w._others(w.laid, 0, n)                    # (where nobody plays the harmony, it is not known how it went)
        for p in w.harmony:
            at, rows = slice(p.on, p.on + p.beats), slice(p.row, p.row + p.beats)
            w.sounding[at], w.carried[at] = turned(material.chances[rows], p.up), np.arange(p.row, p.row + p.beats)
            w.playing[at] = moved(material.sounding_notes(p.source)[rows], p.up)
        w.guide.recall(plan)
        w._recall(max(w.ends.values()))
        w.judge()
        return w

    def _go_by(self, wishes: Wishes, cut: dict[str, int]) -> None:
        """Other wishes. What each lane in `cut` has from its beat there on is dropped."""
        plan, was, self.guide = self.plan, self.guide, Guide(self, wishes)
        self.pool = _but_for(wishes.like, self.material, self.material.songs(self.given))
        self.guide.take_over(was, cut)
        for lane, beat in cut.items():
            self.ends[lane] = min(self.ends[lane], beat)
            plan.rests[lane] = min(plan.rests.get(lane, 0.0), float(plan.when(self.ends[lane])))
        known = max(self.ends.values())
        fades = self.limit is not None and known > self.limit - max(self.fading, 1)         # (what has begun to end ends so)
        if "rest" in cut or not (self.follows or fades or was.beats_by == self.guide.beats_by):
            self._other_beats(known)
        self.guide.makes_beats = not self.follows and plan.grid is not None
        if cut:
            self._drop(cut)
        plan.told, plan.wishes, plan.ends = (), self.guide.asked, False        # (what is told is of the wishes there were)
        self.ended = False

    def _other_beats(self, known: int) -> None:
        """The walk's beats from here on are others than was thought, and so is its end."""
        plan = self.plan
        self.guide.again_from(known)
        if self.follows or self.guide.makes_beats:
            plan.grid = [k * plan.beat for k in range(known + 1)] if plan.grid is None else plan.grid[:known + 1]
        self.limit, self.fading, self._closing = None, 0, False
        if self.seconds is not None and not self.follows:
            self._end_steady(self.seconds)

    def _drop(self, cut: dict[str, int]) -> None:
        """Each of these lanes plays what it played up to its beat, and is planned no further."""
        n = self.ends["rest"]
        kept = {id(p): self._cut_short(p, min(p.beats, self.ends[p.lane] - p.on)) for p in (*self.laid, *self.harmony) if p.on < self.ends[p.lane]}
        self.laid, self.harmony = ([kept[id(p)] for p in pieces if id(p) in kept] for pieces in (self.laid, self.harmony))
        self.sounding, self.playing, self.carried = self.sounding[:n], self.playing[:n], self.carried[:n]
        self._recall(min(cut.values()))

    def _recall(self, first: int) -> None:
        """What it has played, from its pieces: as if they had been planned in the order in which they are heard, and last those before the beat
        `first`, where it goes on."""
        m, heard = self.material, {id(p) for p in self.laid}
        order = sorted((*self.harmony, *(p for p in self.laid if p.lane != "rest")), key=lambda p: (p.on < first, p.on, p.lane != "rest"))
        start = int(m.name[m.song[self.row]])
        names = {id(p): int(m.name[m.song[p.row]]) for p in order}
        self.recent = [start, *(names[id(p)] for p in order if p.on and p.lane not in self.apart)]
        self.apart = {lane: np.random.default_rng([self.options.seed, ADDED.index(lane), first]) for lane in self.apart}
        self.home = {lane: {names[id(p)] for p in order if p.lane == lane and p.on and id(p) in heard} for lane in self.lanes}
        self.home["rest"].add(start)
        self.last = {p.lane: p for p in sorted(order, key=lambda p: p.on)}
        if self.ends["rest"] and "rest" not in self.last:       # (a saved walk in which nobody played the harmony so far)
            self.last["rest"] = self._make("rest", self.row, BAR, 0, 0, float("nan"))
        self._late = deque(sorted(self.laid, key=lambda p: p.on), max(self._late.maxlen or 0, len(self.laid)))
        self.played = {lane: np.zeros(len(m.times), bool) for lane in self.lanes}
        for p in order:
            self.played[p.lane][p.row:p.row + p.beats] = True
        self.rng, self.price = np.random.default_rng([self.options.seed, first]), self.price.upto(first)

    def _cut_short(self, p: PartPiece, beats: int) -> PartPiece:
        """The first beats of a piece, faded as the walk is there; itself if nothing of it changes."""
        fade = self._fade(p.on, beats)
        if beats == p.beats and fade == p.fade:
            return p
        laid, marks = p.laid[:beats + 1], p.marks[:beats + 1]
        return dataclasses.replace(p, beats=beats, fade=fade, laid=laid, marks=marks, source_length=marks[-1] - marks[0],
                                   length=laid[-1] if laid else beats * self.plan.beat)

    def _fade(self, at: int, beats: int) -> tuple[float, float]:
        """How far the end of the walk has faded at the walk's beat `at`, and so many beats later."""
        if self.limit is None or at + beats <= self.limit - self.fading:
            return 0.0, 0.0
        start = self.limit - self.fading
        return (at - start) / self.fading, (at + beats - start) / self.fading

    def _piece(self, lane: str, row: int, beats: int, up: int = 0, agreement: float = float("nan"), source: str = "", of: int = -1,
               like: float = float("nan")) -> PartPiece:
        """The lane's next piece, cut short where the walk ends."""
        if self.limit is not None:
            beats = min(beats, self.limit - self.ends[lane])
        piece = self._make(lane, row, beats, self.ends[lane], up, agreement, source)
        piece.of, piece.like = of, like
        self.played[lane][row:row + beats] = True
        self.ends[lane] += beats
        self.last[lane] = piece
        self._late.append(piece)
        self.laid.append(piece)
        if lane == "rest":
            self.harmony.append(piece)
        return piece

    def _rest(self, lane: str, beats: int) -> None:
        """A lane does not play for so many beats."""
        self.ends[lane] += beats
        self.plan.rests[lane] = self.plan.when(self.ends[lane])

    # --- its beats --------------------------------------------------------------------------

    def _beats_of(self, rows: np.ndarray) -> np.ndarray:
        """How long (s) these beats last in their songs."""
        return self.material.ends[rows] - self.material.times[rows]

    def _go_on(self, durations: np.ndarray) -> None:
        """The walk's next beats."""
        for d in durations.tolist():
            self.plan.grid.append(self.plan.grid[-1] + d)

    def _pace(self, at: int, beats: int) -> float:
        """The walk's mean beat (s) over the `beats` from its beat `at`, as far as they are known."""
        if self.plan.grid is None:
            return self.plan.beat
        a, b = max(0, at), min(at + beats, len(self.plan.grid) - 1)
        return (self.plan.grid[b] - self.plan.grid[a]) / (b - a)

    def _own_pace(self, row: int, beats: int) -> float:
        """The walk's mean beat if the song at `row` gives it."""
        return float(self.material.ends[row + beats - 1] - self.material.times[row]) / beats if self.follows else self.plan.beat

    @property
    def fade_out(self) -> int:
        """The beats a walk of a set length fades over at its end, if so many are left when it is known."""
        return max(0, self.options.mix_fade) * BAR

    def _end_on(self, beat: float) -> None:
        """The walk ends at the bar nearest to its beat `beat`, and fades over what is not planned yet of its last bars."""
        planned = max(self.ends.values())
        self.limit = max(1, int(round(self.guide.last(beat) / BAR)), -(-planned // BAR)) * BAR
        self.fading = min(self.fade_out, self.limit - planned)

    def _end_steady(self, seconds: float) -> None:
        """Where the beat is steady, or goes by the wishes alone, the end is known from the start."""
        self.guide.reach(seconds=seconds + 2 * BAR * self.plan.beat)
        self._end_on(seconds / self.plan.beat if self.plan.grid is None else self.plan.beat_at(seconds))

    def _see_the_end(self, beats: int, pace: float) -> None:
        """Where the beats come one song at a time, the last is known only near the end: once another `beats` would leave no room to
        fade. `pace`: how long a beat is there. To be asked before the pieces that would come so near."""
        if self.limit is not None or self.seconds is None:
            return
        known = len(self.plan.grid) - 1
        left = self.guide.beats_to(self.seconds, pace)
        if self._before_the_end(left) < beats:
            self._end_on(known + left if left > 0 else self.plan.beat_at(self.seconds))

    def _before_the_end(self, left: float) -> float:
        """How many beats can be planned if about so many are `left`, before it has to be known where the walk ends."""
        return (left - self.fade_out) / (1 + max(self.options.mix_stretch, 0.0))

    # --- its pieces -------------------------------------------------------------------------

    def _meanwhile(self, pieces: Iterable[PartPiece], lane: str, at: int, beats: int) -> list[PartPiece]:
        """Those of these pieces that the other lanes play in the `beats` from the walk's beat `at`."""
        return [p for p in pieces if p.lane != lane and p.on < at + beats and p.on + p.beats > at]

    def _make(self, lane: str, row: int, beats: int, at: int, up: int, agreement: float, source: str = "") -> PartPiece:
        """The piece of `beats` beats from `row`, at the walk's beat `at`; `source`: what of its song, or the lane's own part."""
        m, laid, kind = self.material, self.plan.laid(at, beats), self.lanes[lane]
        song = m.song[row]
        start = m.song[self.row]
        _, turn = self.guide.loudness(lane, at, beats)
        up = up if kind.notes else 0
        bend = float(up + m.tuning[start] - m.tuning[song]) if kind.notes else 0.0
        gain = min(self._gain(lane, row, beats, at, source), RAISED if self.options.mix != "handover" or song == start else SONG_RAISED)
        marks = (*m.times[row:row + beats].tolist(), float(m.ends[row + beats - 1]))
        return PartPiece(self.plan.when(at), laid[-1] if laid else beats * self.plan.beat, int(m.track_ids[song]), marks[0], gain,
                         1 - agreement, 1 - agreement, source_length=marks[-1] - marks[0], fade=self._fade(at, beats), lane=lane, on=int(at), row=int(row), beats=int(beats),
                         up=int(up), bend=bend, marks=marks, laid=laid, source=source or kind.part, turn=turn)

    def _gain(self, lane: str, row: int, beats: int, at: int, source: str = "") -> float:
        """By how much (dB) a piece is to be turned up."""
        m, song, start, db = self.material, self.material.song[row], self.material.song[self.row], self.guide.loudness(lane, at, beats)[0]
        part = self.lanes[lane].part
        if song == start and source in ("", part):              # its own balance: if it plays itself, and the walk is asked to be louder where it is
            here = self.level.db(row, beats) if self.level and lane in self.own and self.guide.sets_loudness(lane) else None
            return db - (here or 0.0)                           # louder too, that is there already
        if self.options.mix == "handover":                      # one gain for the whole song: its own balance
            return float(m.loud[start] - m.loud[song])
        own, like = m.part_db(row, beats, source or part), self.reference.get(lane)
        if like is None:                                        # (an added lane)
            like = m.usual_db[source or part] + float(m.loud[start])
        return db if np.isnan(own) else like - own + db

    def too_soft(self, p: PartPiece) -> float:
        """How much softer (dB) a piece is than it should be, as it is raised no further."""
        return max(0.0, self._gain(p.lane, p.row, p.beats, p.on, p.source) - p.gain_db)

    # --- choosing ---------------------------------------------------------------------------

    def _lately(self, recent: int, lane: str = "", meanwhile: Iterable[PartPiece] = (), at: int | None = None) -> list[int]:
        """The songs (`name`) of the last `recent` pieces, which are not to come again so soon; but where only few songs are wanted, a
        `lane` may go on with those it has played itself. (Not with those of the others: half of the walk would be whole songs again.) If pieces are as
        long as they fit, the harmony is known so far ahead that its songs may not be among those any more: then also those that play `meanwhile`, and
        for the harmony its last. An added lane plays none of those that play `meanwhile` in any case, and goes by its own pieces (`parts_added.lately`), up
        to the walk's beat `at` or to where it is planned."""
        m = self.material
        names = lately(self, lane, recent, self.ends[lane] if at is None else at) if lane in self.apart else self.recent[-recent:] if recent else []
        if lane in self.last:
            names = [name for name in names if not self._may_return(name, lane)]
        if lane not in self.apart and (recent < 2 or not self.options.mix_fit):
            return names
        return [*names, *(int(m.name[m.song[p.row]]) for p in (*meanwhile, *([self.last[lane]] if lane == "rest" else [])))]

    def _may_return(self, name: int, lane: str) -> bool:
        """Whether a lane may play a song (`name`) again soon. The harmony not its last: it would go on with it to its end."""
        m = self.material
        return self.options.mix_few > 0 and name in self.home[lane] and not (lane == "rest" and name == m.name[m.song[self.last[lane].row]])

    def _free(self, s: np.ndarray, beat: np.ndarray, shut: list[int], pace: float) -> np.ndarray:
        """Which of these windows may come: near enough to the walk's `pace`, of the songs there are to choose from, and not of those
        `shut` out (`_lately`)."""
        m, most = self.material, (1 + max(self.options.mix_stretch, 0.0)) * 2 ** 1e-3
        ok = (beat <= pace * most) & (beat * most >= pace)
        ok &= self.pool[m.song[s]]
        if shut:
            ok &= ~np.isin(m.name[m.song[s]], shut)
        return np.flatnonzero(ok)

    def _able(self, s: np.ndarray, n: int, lane: str, source: str) -> np.ndarray:
        return can_carry(self.material, s, n, self.lanes[lane], source)

    @cached_property
    def able(self) -> dict[str, int]:
        """How many songs, but for the starting one, have somebody for the harmony (*rest*) and for the tune (*voice*) of a patchwork."""
        m, found = self.material, {}
        for lane in ("rest", "voice"):
            n = self.lanes[lane].long * self.unit
            s = m.windows(n)[0]
            s = s[self.pool[m.song[s]] & (m.name[m.song[s]] != m.name[m.song[self.row]])]
            can = [s[self._able(s, n, lane, source)] for source in self.band[lane] if source in m.level]
            found[lane] = len(np.unique(m.song[np.concatenate(can)])) if can else 0
        return found

    def _new(self, s: np.ndarray, n: int, lane: str) -> np.ndarray:
        """Whether a lane has played none of the n beats from each of s, which are in order."""
        heard, new = np.flatnonzero(self.played[lane]), np.ones(len(s), bool)
        gap = np.flatnonzero(np.diff(heard) > 1) + 1
        for first, last in zip(heard[np.r_[0, gap]], heard[np.r_[gap - 1, -1]]) if len(heard) else ():
            new[np.searchsorted(s, first - n, "right"):np.searchsorted(s, last, "right")] = False
        return new

    def _offers(self, lane: str, n: int, shut: list[int], pace: float, meanwhile: Iterable[PartPiece] = (),
                players: Iterable[str] | None = None, late: int = 0) -> list[Offer]:
        """What a lane of a patchwork may play for n beats, from each of its sources (or of these `players`), but for the songs `shut` out;
        `pace`: the walk's beat then (s); `meanwhile`: what sounds then; `late`: on which beat of a bar it starts."""
        m, out = self.material, []
        s, beat = m.windows(n, late)
        i = self._free(s, beat, shut, pace)
        i = i[self._new(s[i], n, lane)]
        for source in players or self.band[lane]:
            if source not in m.level:                           # no song has it
                continue
            k = i[self._able(s[i], n, lane, source)]
            if taken := self._taken(source, meanwhile):
                k = k[~np.isin(m.track_ids[m.song[s[k]]], taken)]
            out.append(Offer(source, s[k], beat[k]))
        return out

    def _taken(self, source: str, meanwhile: Iterable[PartPiece]) -> list[int]:
        """The songs (track ids) of which a source cannot play beside these pieces, as its sound would be heard twice."""
        return [p.track_id for p in meanwhile if doubled(source, p.source)]

    def _like(self, lane: str, beats: int, pace: float, offers: list[Offer], own: Extra | None, sounding: np.ndarray | None = None,
              like: ByKey | None = None) -> Choice | None:
        """What a lane may best play next among these `offers` for a section that comes back. Beside what counts anywhere, `own` and `like`
        add to their value."""
        t, kind = self.ends[lane], self.lanes[lane]
        extra = together(own, self._edges(beats) if kind.tune else None, self._whole_notes(beats) if kind.notes else None,
                         keeps_time(self, lane, t, beats, self._late), self._known_songs(lane), self.guide.tempo(t, beats) if lane == "rest" else None,
                         *self.guide.costs(lane, t, beats))
        notes = both(like and once(like), self._on_the_rest(t, beats) if kind.beside else None)
        return self._choose(lambda _: offers, pace, sounding, extra=extra, notes=both(notes, hears(self, lane, t, beats, self._late)), recents=(0,))

    def _whole(self, n: int, recent: int, pace: float) -> list[Offer]:
        """The windows of n beats in which a whole song may take over (handover)."""
        s, beat = self.material.windows(n)
        i = self._free(s, beat, self._lately(recent), pace)
        for part, needs in SOLID.items():
            i = i[_plays_well(self.material, s[i], n, part, *needs)]
            i = i[self._new(s[i], n, part)]
        return [Offer("", s[i], beat[i])]

    def _choose(self, offers: Callable[[int], list[Offer]], pace: float, sounding: np.ndarray | None, before: int = 0, extra=None,
                notes=None, company: Callable[[Choice], float] | None = None, recents: tuple[int, ...] | None = None,
                look: int = LOOK, least: float = -np.inf) -> Choice | None:
        """What fits best the walk's `pace` and what sounds, `sounding`, from `before` beats before the piece; picked among the best
        `variety` songs. `offers(recent)`: the windows to choose from, without the songs of the last `recent` pieces. `extra(source, rows)` adds
        to their value and `notes(source, rows, semitones)` to that of each key (see `_best_key`). `company(choice)` adds to
        the value of the `look` best. Songs heard lately come back if nothing else is left, all but the last. None if nothing
        can be played, or nothing that agrees with what sounds by `least`."""
        o = self.options
        for recent in dict.fromkeys(recents or (max(1, o.no_repeat), 1)):
            if found := self._offered(offers, (recent,), sounding, before):
                rows, value, up, agreement = self._worth(found, pace, sounding, before, extra, notes)
                value[agreement < least] = -np.inf
                if np.isfinite(value).any():
                    break
        else:
            return None
        order = self._best_places(rows, value)[:max(1, o.variety, look if company else 1)]
        source = np.repeat(np.arange(len(found)), [len(x.rows) for x in found])

        def choice(k: int) -> Choice:
            return Choice(int(rows[k]), int(up[k]), float(agreement[k]), float(value[k]), found[source[k]].source)
        if company:
            value[order] += [company(choice(k)) for k in order]
        return choice(order[pick(-value[order], o.variety, self.rng, TEMPERATURE)])

    def _offered(self, offers: Callable[[int], list[Offer]], recents: Iterable[int], sounding: np.ndarray | None, before: int = 0) -> list[Offer]:
        """What there is to choose from, without the songs of as many of the last pieces as leaves something."""
        for recent in dict.fromkeys(recents):
            found = offers(recent)
            if sounding is not None:                            # what is compared lies within the song
                found = [offer.within(self.material, before, len(sounding)) for offer in found]
            if found := [offer for offer in found if len(offer.rows)]:
                return found
        return []

    def _worth(self, found: list[Offer], pace: float, sounding: np.ndarray | None, before: int, extra: Extra | None, notes: ByKey | None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Of each piece on offer: its first beat, what it is worth, its key and its agreement."""
        rows, beat = np.concatenate([x.rows for x in found]), np.concatenate([x.beat for x in found])
        value = -STRETCH_COST * np.abs(np.log2(beat / pace)) / np.log2(1.12)
        if extra is not None:
            value = value + np.concatenate([extra(x.source, x.rows) for x in found])
        up, agreement = np.zeros(len(rows), int), np.full(len(rows), np.nan)
        if sounding is not None and len(sounding):
            best, up, agreement = self._best_key(rows - before, sounding, of_all(notes, found))
            value = value + best
        return rows, value, up, agreement

    def _best_places(self, rows: np.ndarray, value: np.ndarray) -> np.ndarray:
        """The best place of each song among these, the best song's first: which of them."""
        order = np.argsort(-value, kind="stable")
        _, once = np.unique(self.material.song[rows[order]], return_index=True)
        return order[np.sort(once)]

    def one_of(self, rows: np.ndarray, value: np.ndarray) -> int:
        """Which one of these places: the best of one of the best `variety` songs."""
        order = self._best_places(rows, value)[:max(1, self.options.variety)]
        return int(order[pick(-value[order], self.options.variety, self.rng, TEMPERATURE)])

    def _best_key(self, starts: np.ndarray, sounding: np.ndarray, notes: Callable[[int], np.ndarray] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For the passage at each start: its agreement with what sounds less what its best key costs, that key, and the
        agreement. `notes(semitones)`: how well its notes fit if it is moved so far, `NOTES` times which counts too."""
        m, n = self.material, len(sounding)
        best, up = np.full(len(starts), -np.inf), np.zeros(len(starts), int)
        agreement, found = np.zeros(len(starts)), np.empty(len(starts), np.float32)
        weights = _weights(m.chord, starts, n)
        own = _weights(sounding.argmax(1).astype(np.int64), np.array([0]), n)[0]
        for r in sorted(range(-self.options.mix_keys, self.options.mix_keys + 1), key=abs):
            # (a piece moved up by r agrees with what sounds as it does, unmoved, with that moved down)
            _agree(m.chances, starts, weights, turned(sounding, -r).astype(np.float32), own, found)
            v = found - KEY_COST * abs(r)
            if notes is not None:
                v = v + NOTES * notes(r)
            better = v > best
            best[better], up[better], agreement[better] = v[better], r, found[better]
        return best, up, agreement

    def _heard(self, row: int, lane: str = "") -> None:
        name = int(self.material.name[self.material.song[row]])
        if lane not in self.apart:
            self.recent.append(name)
        if lane:
            self.home[lane].add(name)

    # --- patchwork --------------------------------------------------------------------------

    def _patch(self) -> list[PartPiece]:
        """The next piece of the lane that is planned the least far, after the rest's where it needs its chords."""
        self.guide.reach(max(self.ends.values()) + 4 * self.unit)
        if not self.last:
            if not self.own:
                return self._open()
            self._come_from_its_song()
        lane = self.least_far(self.lanes)
        if lane in self.apart:
            lane = waits_for(self, lane) or lane
        if lane in self.apart:
            return join(self, lane)
        if lane in self.own:
            return self._go_on_with_its_own(lane)
        if not self.ends[lane] and not self.own and (n := self._stay(lane)):     # (other wishes for this lane alone: it starts with the others' song)
            return [self._piece(lane, self.row, min(n, self.ends["rest"]), self.up)]
        kind, usual = self.lanes[lane], self.lanes[lane].long * self.unit
        t, was = self.ends[lane], due(self, lane)               # (where its section comes back: as long as it played there the first time)
        fits = was is None and self._fits(lane)                 # (then these are the beats that its draft goes ahead)
        beats = was.beats if was else self.guide.left(lane, ahead_of(self._mean(lane, t))) if fits else self.guide.room(lane, usual)
        if self.limit is not None:
            beats = min(beats, self.limit - t)
            if beats <= 0:
                self.ended = True
                return []
        if self._closing:
            beats = min(beats, (self.ends["rest"] - t) // BAR * BAR)
            if beats <= 0:
                self.ended = True
                return []
        left = self._till_a_change(lane) if not kind.notes and was is None and self.options.mix_fit else 0
        ahead = max([beats, *lengths(usual, left)])
        if lane == "rest" or ((kind.notes or self.follows or self._minds_sound) and self.ends["rest"] < t + ahead):
            return self._lead()
        silent = was is not None and was.piece is None and self.guide.players(lane, t) == self.guide.players(lane, was.first)
        if silent or self.guide.players(lane, t) == () or (lane == "voice" and self.guide.solo(t)):     # nobody is to play, or the harmony has the tune
            self._rest(lane, beats)
            return []
        if fits:
            beats = as_it_fits(self, lane, beats, self._mean(lane, t)) or min(beats, self.guide.room(lane, usual))
        meanwhile = self._meanwhile(self._late, lane, t, beats)
        if was and (again := comes_back(self, lane, was, beats, meanwhile)):
            self.guide.not_there_either(lane, t, was.first)
            return [self._take(lane, again, beats)]
        found = self.best(lane, beats, meanwhile)
        if found is None:                                       # nobody can play: a rest of one piece
            self._rest(lane, beats)
            return []
        return [self._take(lane, found, best_end(self, lane, found, beats, usual, left) if left else beats)]

    def least_far(self, lanes: Iterable[str]) -> str:
        """Which of these lanes is planned the least far; of some as far the harmony, or the highest."""
        return min(lanes, key=lambda key: (self.ends[key], key != "rest"))

    @contextmanager
    def by_itself(self, lane: str) -> Generator[None]:
        """Meanwhile the draw is that of an added lane alone."""
        kept, self.rng = self.rng, self.apart[lane]
        try:
            yield
        finally:
            self.rng = kept

    def best(self, lane: str, beats: int, meanwhile: list[PartPiece]) -> Choice | None:
        """What a lane that does not lead goes on with for so many beats, while these sound: by those who are asked for, or else by any that may play."""
        t, pace = self.ends[lane], self._pace(self.ends[lane], beats)
        sounding, extra, notes = self._beside_the_rest(lane, t, beats)

        def among(players: tuple[str, ...] | None) -> Choice | None:
            return self._choose(lambda recent: self._offers(lane, beats, self._lately(recent, lane, meanwhile), pace, meanwhile, players, t % BAR), pace, sounding,
                                extra=extra, notes=notes, recents=self.recents(players), least=self.lanes[lane].least)
        return self._asked(lane, t, beats, among)

    def _beside_the_rest(self, lane: str, t: int, beats: int) -> tuple[np.ndarray | None, Extra | None, ByKey | None]:
        """What a piece of a lane for the `beats` from the walk's beat t is judged by: the chords that sound, if they matter to it, and what else adds to
        its value (`_choose`)."""
        alike, asked = self._beside(self.carried[t:t + beats], beats), self.guide.costs(lane, t, beats)
        if not self.lanes[lane].beside:
            return None, together(lambda _, s: self._groove(s, beats, self.last.get(lane)), alike, self._known_songs(lane), *asked), None
        cuts = together(self._edges(beats) if self.lanes[lane].tune else None, self._whole_notes(beats))
        if cuts and self._fits(lane):                           # (the worth of a piece counts for each of its beats, and it is cut but once)
            cuts = times(self._mean(lane, t) / beats, cuts)
        cuts, notes = together(cuts, keeps_time(self, lane, t, beats, self._late)), both(self._on_the_rest(t, beats), hears(self, lane, t, beats, self._late))
        return self.sounding[t:t + beats], together(cuts, alike, self._known_songs(lane), *asked), notes

    def _till_a_change(self, lane: str) -> int:
        """In how many beats something changes for the harmony or the drums: something else is asked for, or the walk ends, or its beats. No more than
        what two pieces could take."""
        t = self.ends[lane]
        left = self.guide.even(t, self.guide.left(lane, 2 * self.lanes[lane].long * self.unit))
        if self.limit is not None:
            left = min(left, self.limit - t)
        return min(left, (self.ends["rest"] - t) // BAR * BAR) if self._closing and lane != "rest" else left

    def lasts(self, lane: str, found: Choice, beats: int, pace: float | None = None) -> bool:
        """Whether a lane could play what was found for it for so many beats. `pace`: the beat (s) that it has to be near to, if not the walk's there."""
        m, t, source, (s, beat) = self.material, self.ends[lane], found.source or self.lanes[lane].part, self.material.windows(beats)
        k = np.flatnonzero(s == found.row)
        if not len(k):
            return False
        pace = pace or (self._own_pace(found.row, beats) if lane == "rest" and self.follows else self._pace(t, beats))
        return bool(len(self._free(s[k], beat[k], [], pace)) and self._able(s[k], beats, lane, source)[0] and self._new(s[k], beats, lane)[0]
                    and m.track_ids[m.song[found.row]] not in self._taken(source, self._meanwhile(self._late, lane, t, beats)))

    def worth_after(self, lane: str, found: Choice, ends: list[int], beats: int) -> np.ndarray:
        """What the best piece of so many beats would be worth that the harmony, or the drums, could go on with, if they played what was `found` for each of these
        numbers of beats before; less what that end breaks. Judged by what is asked for where it starts."""
        m, t, row, players = self.material, self.ends[lane], found.row, self.guide.players(lane, self.ends[lane]) or None
        recent, source, harmony = max(1, self.options.no_repeat), found.source or self.lanes[lane].part, lane == "rest"
        shut, closes = [*(self._lately(recent - 1, lane) if recent > 1 else []), int(m.name[m.song[row]])], int(m.offsets[m.song[row] + 1])
        pace = self._own_pace(row, ends[0]) if harmony and self.follows else self._pace(t, ends[-1])
        offers = self._offered(lambda _: self._offers(lane, beats, shut, pace, (), players), (0,), m.chances[:2 * JOIN] if harmony else None, JOIN if harmony else 0)
        if not offers:
            return np.full(len(ends), NOWHERE)
        # What does not depend on the end, or hardly: how it sounds beside all of the piece before it.
        extra = together(*((self._harmony(beats, players), self._beside(np.arange(row, row + ends[-1]), beats), self._whole_notes(beats),
                            self.guide.tempo(t, beats), self._into_a_phrase()) if harmony else ()), self._known_songs(), *self.guide.costs(lane, t, beats))
        rows, worth, *_ = self._worth(offers, pace, None, 0, extra, None)
        notes = of_all(self._chords_wished(t, beats) if harmony else None, offers)

        def after(n: int) -> float:
            end, same = row + n, min(2 * BAR, beats, n)
            if self.limit is not None and t + n >= self.limit:
                return 1.0                                      # (nothing has to come)
            if not harmony:
                return float((worth + self._groove_cost(end - same, rows, same)).max())
            if end + JOIN > closes:
                return NOWHERE
            broken = HELD_COST * float(m.held[source][end - 1, 1]) if self.options.mix_finish and source in m.held else 0.0
            return float((worth + self._best_key(rows - JOIN, turned(m.chances[end - JOIN:end + JOIN], found.up), notes)[0]).max()) - broken
        return np.array([after(n) for n in ends])

    def _into_a_phrase(self) -> Extra | None:
        """What it is worth to a piece of the harmony to begin with a phrase of its song."""
        m = self.material
        return (lambda _, s: INTO * (m.turn(s) > 0)) if self.options.mix_fit and m.turns is not None else None

    def _fits(self, lane: str) -> bool:
        """Whether the pieces of a lane are as long as they fit beside the harmony."""
        return self.options.mix_fit and self.lanes[lane].beside

    def _mean(self, lane: str, t: int) -> float:
        """How many beats the pieces of a lane are to last on average, from the walk's beat t on."""
        return self.lanes[lane].long * (self.options.mix_beats or max(BAR, self.options.piece / self._pace(t, 2 * self.unit)))

    def could_play(self, lane: str, t: int, beats: int, players: tuple[str, ...] | None, recent: int | None = None) -> list[Offer]:
        """What a lane could play for the `beats` from the walk's beat t, which may be some way off; without the songs of the last `recent` pieces, or of as
        many as leaves something."""
        if self.guide.even(t, beats) < beats:
            return []
        pace, meanwhile = self._pace(t, beats), self._meanwhile(self._late, lane, t, beats)
        return self._offered(lambda recent: self._offers(lane, beats, self._lately(recent, lane, meanwhile, t), pace, meanwhile, players, t % BAR),
                             self.recents(players) if recent is None else (recent,), None)

    def best_worth(self, lane: str, t: int, beats: int, offers: list[Offer]) -> float:
        """What the best of these pieces is worth there; −inf if none agrees enough with the harmony."""
        sounding, extra, notes = self._beside_the_rest(lane, t, beats)
        _, value, _, agreement = self._worth(offers, self._pace(t, beats), sounding, 0, extra, notes)
        return float(value[~(agreement < self.lanes[lane].least)].max(initial=-np.inf))

    def _come_from_its_song(self) -> None:
        """The others come in at once where the song itself plays a lane: what they have to go on from is what it plays just before."""
        row = max(self.row - BAR, int(self.material.offsets[self.material.song[self.row]]))
        self.last["rest"] = self._make("rest", row, BAR, 0, 0, float("nan"))

    def _go_on_with_its_own(self, lane: str) -> list[PartPiece]:
        """The next piece of a lane that the song which the walk is like plays itself: where the walk is in it."""
        t = self.ends[lane]
        beats, row = min(self.guide.room(lane, self.lanes[lane].long * self.unit), len(self.beats) - t), self.row + t
        beats = beats if self.limit is None else min(beats, self.limit - t)
        if beats <= 0:
            self.ended = True
            return []
        silent, agreement = self.guide.players(lane, t) == (), float("nan")
        if lane == "rest":
            self._sounds(row, beats, 0, lane)
        elif self.lanes[lane].notes:
            agreement = self._agrees(row, 0, self.sounding[t:t + beats])
        if silent and lane != "rest":
            self._rest(lane, beats)
            return []
        return self._unheard(Choice(row, 0, agreement, 0.0, lane), beats) if silent else [self._piece(lane, row, beats, 0, agreement)]

    def _take(self, lane: str, found: Choice, beats: int) -> PartPiece:
        self._heard(found.row, lane)
        return self._piece(lane, found.row, beats, found.up, found.agreement, found.source, found.of, found.like)

    def _asked(self, lane: str, t: int, beats: int, among: Callable[[tuple[str, ...] | None], Choice | None]) -> Choice | None:
        """What a lane may play from the walk's beat t: by those who are asked for there, or else by any that the options allow.
        `among(players)` chooses; None are those of the options."""
        if players := self.guide.players(lane, t):
            if found := among(players):
                return found
            s, m = self.material.windows(beats)[0], self.material
            anywhere = any(self._able(s, beats, lane, name)[self.pool[m.song[s]]].any() for name in players if name in m.level)
            self.guide.not_there(lane, t, who_is_missing(players, self.lanes[lane], anywhere))
        return among(None)

    def recents(self, players: tuple[str, ...] | None) -> tuple[int, ...]:
        """How many of the last songs are left out, and how many if nothing else is left; one who is asked for may play on in the same
        song."""
        return tuple(dict.fromkeys((max(1, self.options.no_repeat), 1, *((0,) if players else ()))))

    def _open(self) -> list[PartPiece]:
        """The starting song, whole, each lane for as long as `Lane.first` says; the voice to where it is quiet. A lane in which somebody else is
        asked for, or nobody, is not opened here; the harmony always is."""
        new, stays, before = [], {}, self.guide.expected()
        for lane in self.lanes:
            if n := self._stay(lane):
                stays[lane] = n
        if self.follows:
            self._see_the_end(stays["rest"], self.plan.beat)
            self._go_on(self._beats_of(np.arange(self.row, self.row + stays["rest"])))
        for lane, n in stays.items():
            if lane == "voice" and self.ends["rest"] < n and (self.follows or self.guide.brings(0)):
                new += self._lead()                             # (its last beats are laid on those of the next harmony, or that has a tune)
                n = self.guide.room(lane, min(n, self.ends["rest"]))
            if lane == "rest":
                source = self._first_harmony(n)
                self._sounds(self.row, n, self.up, source or lane)
                new += self._unheard(Choice(self.row, self.up, float("nan"), 0.0, lane), n) if source is None else [
                    self._piece(lane, self.row, n, self.up, source=source)]
                solo, start = self.guide.brings(0) if source == lane else (), Offer(lane, np.array([self.row]), np.zeros(1))
                if solo and len(self._led_by(solo, n, [start])[0].rows):
                    self.guide.solos[0] = self.ends[lane]
                self.guide.settle(0, before)
            else:                                               # (the harmony may have to change before they would)
                new.append(self._piece(lane, self.row, min(n, stays["rest"]) if self.follows and lane != "voice" else n, self.up))
        return new

    def _stay(self, lane: str) -> int:
        """For how many beats a lane opens with the starting song; 0: it does not."""
        kind = self.lanes[lane]
        if not kind.first:
            return 0
        n = min(max(BAR, int(kind.first * self.unit / BAR) * BAR), max(BAR, self.run // BAR * BAR), self.run)
        if kind.tune and (near := [k for k in (n - BAR, n, n + BAR) if BAR <= k <= self.run]):
            n = min(near, key=lambda k: float(self._loud_edge(np.array([self.row + k]))[0]) + abs(k - n) / 100)
        players = self.guide.players(lane, 0)
        return self.guide.room(lane, n) if lane == "rest" or players is None or kind.part in players else 0

    def _first_harmony(self, beats: int) -> str | None:
        """Who plays the harmony of the starting song: all of its rest, or whom one asks for if it is there; None: nobody."""
        players = self.guide.players("rest", 0)
        if players is None or "rest" in players:
            return "rest"
        for name in players:
            if name in self.material.level and self._able(np.array([self.row]), beats, "rest", name)[0]:
                return name
        if players:
            self.guide.not_there("rest", 0, "the walk starts with this song")
        return "rest" if players else None

    def _unheard(self, found: Choice, beats: int) -> list[PartPiece]:
        """The harmony goes this way, but nobody plays it: the others are chosen beside it, and the next piece of it follows it."""
        beats = beats if self.limit is None else min(beats, self.limit - self.ends["rest"])
        self.last["rest"] = piece = self._make("rest", found.row, beats, self.ends["rest"], found.up, float("nan"))
        piece.of, piece.like = found.of, found.like
        self.harmony.append(self.last["rest"])
        self._rest("rest", beats)
        return []

    def _sounds(self, row: int, beats: int, up: int, source: str) -> None:
        m = self.material
        self.sounding = np.concatenate([self.sounding, turned(m.chances[row:row + beats], up)])
        self.playing = np.concatenate([self.playing, moved(m.sounding_notes(source)[row:row + beats], up)])
        self.carried = np.concatenate([self.carried, np.arange(row, row + beats)])

    @property
    def _minds_sound(self) -> bool:
        return self.options.mix_alike > 0 and bool(self.material.sound)

    def _beside(self, rows: np.ndarray, beats: int) -> Extra | None:
        """What it costs a piece of so many beats to sound unlike these rows."""
        if not self._minds_sound or not len(rows):
            return None
        return lambda _, s: -self.options.mix_alike * self.material.unlike(s, beats, rows)

    def _edges(self, beats: int) -> Extra:
        """What it costs the tune to be cut where it sounds, at the start of a piece of so many beats and at its end."""
        return lambda source, s: -EDGE_COST * (self._loud_edge(s, source) + self._loud_edge(s + beats, source))

    def _whole_notes(self, beats: int) -> Extra | None:
        """What it costs a piece of so many beats to break notes that are held, where it starts and where it ends."""
        m = self.material
        if not self.options.mix_finish or not m.held:
            return None
        return lambda source, s: -HELD_COST * m.broken(s, beats, source)

    def _known_songs(self, lane: str = "") -> Extra | None:
        """What it is worth to a piece that its song has been played before in the walk, in whichever lane; the first four do not go by the added ones."""
        if self.options.mix_few <= 0:
            return None
        known = list(set().union(*(names for other, names in self.home.items() if lane in self.apart or other not in self.apart)))
        m, worth = self.material, FEW * self.options.mix_few
        return lambda _, s: worth * np.isin(m.name[m.song[s]], known)

    def _on_the_rest(self, t: int, beats: int) -> Callable[[str, np.ndarray, int], np.ndarray]:
        """How well the notes of a source fit those the rest plays in the `beats` from the walk's beat t."""
        notes = self.material.notes

        def fit(source: str, rows: np.ndarray, up: int) -> np.ndarray:
            if source not in notes:
                return np.zeros(len(rows), np.float32)
            return fits(notes[source], rows, self.playing[t:t + beats], np.zeros(1, int), beats, up)
        return fit

    def _lead(self) -> list[PartPiece]:
        """The rest goes on: with what its section had the first time, or elsewhere."""
        if "rest" in self.own:
            return self._go_on_with_its_own("rest")
        t, was = self.ends["rest"], due(self, "rest")
        again = comes_back(self, "rest", was, was.beats, self._meanwhile(self._late, "rest", t, was.beats)) if was else None
        if was and again:                                       # (the beat it goes on with, if another at once)
            jump = self._own_pace(again.row, was.beats)
            self.guide.goes_on(t, jump)
        else:
            jump = self.guide.jump(t)
        beats, players = was.beats if was else self.guide.room("rest", self.lanes["rest"].long * self.unit), self.guide.players("rest", t)
        now, before = self._pace(*((t - 2 * BAR, 2 * BAR) if self.follows else (t, beats))), self.guide.expected()
        self._see_the_end(beats + ON_TO if before else beats, jump or now)
        if self.limit is not None and t >= self.limit:
            return []
        found, solo, beats = (again, self.guide.solo(was.first), beats) if was and again else self._lead_on(beats, now, jump)
        if found is None:                                       # nothing left that could lead
            self._closing = True
            return []
        if was is None and self.options.mix_fit and self.guide.chords.at(t, 1) is None and not solo:   # (few songs play chords that are asked for: `_lead_on`)
            pace = min((now, jump or now), key=lambda pace: abs(np.log2(self._own_pace(found.row, beats) / pace))) if self.follows else None
            left = self._till_a_change("rest")
            if self.limit is None and self.seconds is not None:
                left = min(left, int(self._before_the_end(self.guide.beats_to(self.seconds, jump or now)) - (ON_TO if before else 0)) // BAR * BAR)
            beats = best_end(self, "rest", found, beats, self.lanes["rest"].long * self.unit, left, pace)
        if self.follows and before:
            beats = self.guide.fitted(beats, before, self.plan.grid[-1] + np.cumsum(self._beats_of(
                np.arange(found.row, found.row + self._could_last(found, beats))))[BAR - 1::BAR])
        self._sounds(found.row, beats, found.up, found.source)
        if self.follows:
            if jump:
                self.guide.went_on(t, now, self._own_pace(found.row, beats))
            self._go_on(self._beats_of(np.arange(found.row, found.row + beats)))
        if players == ():
            self._heard(found.row)
            new = self._unheard(found, beats)
        else:
            new = [self._take("rest", found, beats)]
        if solo:
            self.guide.solos[t] = self.ends["rest"]
        self.guide.settle(t, before)
        return new

    def _lead_on(self, beats: int, now: float, jump: float | None) -> tuple[Choice | None, bool, int]:
        """The harmony's next piece, elsewhere; whether an instrument that is asked for leads its song there; and its beats. `now`: the walk's beat
        (s); `jump`: that of a tempo that is asked for and too far to be stretched to. Few songs play the chords asked for as long as a piece of
        the harmony is, so it may be shorter then."""
        t, lengths = self.ends["rest"], [beats]
        while self.guide.chords.at(t, 1) is not None and (half := (lengths[-1] // 2 + BAR - 1) // BAR * BAR) >= SHORTEST:
            lengths.append(half)
        if len(lengths) > 1:                                    # (what company they would find is looked at for one of them only: it takes long)
            tried = [(self._lead_for(n, now, jump, alone=True)[0], n) for n in lengths]
            beats = max(((choice.value - SHORTER * np.log2(beats / n), n) for choice, n in tried if choice), default=(0.0, beats))[1]
        found, solo = self._lead_for(beats, now, jump)
        if found and self.guide.brings(t) and not solo and self.guide.players("rest", t) != ():
            self.guide.not_there("voice", t, "over the harmony of another song: where it leads, nothing fits here", there=True)
        return found, solo, beats

    def _lead_for(self, beats: int, now: float, jump: float | None, alone: bool = False) -> tuple[Choice | None, bool]:
        """The same for so many beats. The beats before the place are compared with those just played, and its first with those that were due, or
        with the chords that are asked for: a song that has them may then play on. `alone`: whatever company it would find."""
        m, last, t = self.material, self.last["rest"], self.ends["rest"]
        end = last.row + last.beats
        song = m.song[last.row]
        a, b = max(int(m.offsets[song]), end - JOIN), min(int(m.offsets[song + 1]), end + JOIN)
        meanwhile, players, tune = self._meanwhile(self._late, "rest", t, beats), self.guide.players("rest", t), self.guide.players("voice", t)
        sounding, asked = turned(m.chances[a:b], last.up), self.guide.chords.at(t, JOIN)
        if asked is not None:
            sounding = np.concatenate([sounding[:end - a], asked]).astype(np.float32)
        costs = together(self._beside(self.carried[-2 * BAR:], beats), self._whole_notes(beats), self._known_songs(),
                         None if asked is None else lambda _, s: STAY * (m.name[m.song[s]] == m.name[song]),
                         self.guide.tempo(t, beats), *self.guide.costs("rest", t, beats), self._into_a_phrase())
        brings = () if players == () else self.guide.brings(t)

        def among(players: tuple[str, ...] | None, pace: float, solo: tuple[str, ...] = ()) -> Choice | None:
            return self._choose(lambda recent: self._led_by(solo, beats, self._offers(
                "rest", beats, self._lately(recent, "rest", meanwhile), pace, meanwhile, players)), pace, sounding, before=end - a,
                                company=None if alone else lambda lead: self._company(lead, beats, ("bass",) if solo else ("bass", "voice")),
                                extra=together(self._harmony(beats, players), costs), notes=self._chords_wished(t, beats),
                                recents=self.recents(players) if asked is None else (0,), look=LOOK_FOR if tune and "voice" not in tune else LOOK)
        for pace in (now,) if jump is None else (jump, now):
            found = among(("rest",), pace, brings) if brings else None
            solo = found is not None
            found = found or self._asked("rest", t, beats, lambda players, pace=pace: among(players, pace))
            if found is not None:
                break
        else:
            return None, False
        return found, solo

    def _led_by(self, names: tuple[str, ...], beats: int, offers: list[Offer]) -> list[Offer]:
        """Those of these pieces, of so many beats, in which one of these instruments leads its song; all of them if none is named."""
        if not names:
            return offers
        led = [np.any([self.material.leading(x.rows, beats, name) >= LEADS for name in names], axis=0) for x in offers]
        return [Offer(x.source, x.rows[k], x.beat[k]) for x, k in zip(offers, led)]

    def _could_last(self, found: Choice, beats: int) -> int:
        """For how many beats a piece chosen for the harmony could play, up to `ON_TO` more than those it was chosen for."""
        return next((n for n in range(beats + ON_TO, beats, -BAR) if self.lasts("rest", found, n)), beats)

    def _chords_wished(self, t: int, beats: int) -> ByKey | None:
        """What it is worth to the harmony's piece from the walk's beat t to lie in the key, and to have the chords, that are asked for."""
        asked, m, worth = self.guide.chords.at(t, beats), self.material, self.guide.key(t, beats)
        if asked is not None:
            own = _weights(asked.argmax(1).astype(np.int64), np.array([0]), beats)[0]

            def agree(_: str, rows: np.ndarray, up: int, asked=asked) -> np.ndarray:
                found = np.empty(len(rows), np.float32)
                _agree(m.chances, rows, _weights(m.chord, rows, beats), turned(asked, -up).astype(np.float32), own, found)
                return self.guide.strength * CHORDS_WORTH * found
            worth = both(worth, agree)
        return worth and once(worth)

    def _harmony(self, beats: int, players: tuple[str, ...] | None = None) -> Extra:
        """What it costs a piece of so many beats for the harmony to stay on a chord; and an instrument, or the rest beside one, to
        play little of its chords: a trumpet's line instead of a piano's hands. `players`: those asked for, if not those of the options."""
        m, bare = self.material, BARE_COST if (players or self.band["rest"]) != ("rest",) else 0.0
        return lambda source, s: -DULL_COST * m.dull(s, beats) - (bare * (1 - m.holds(s, beats, source)) if bare else 0.0)

    def _company(self, lead: Choice, beats: int, others: tuple[str, ...] = ("bass", "voice")) -> float:
        """What a piece for the rest, of so many beats, is worth to the `others`: how well the best bass and the best tune of other songs would
        agree with its first ones."""
        u, t, total = min(self.unit, beats), self.ends["rest"], 0.0
        sounding = turned(self.material.chances[lead.row:lead.row + u], lead.up)
        pace, own = self._own_pace(lead.row, u) if self.follows else self._pace(t, u), int(self.material.name[self.material.song[lead.row]])
        for lane in others:
            players = self.guide.players(lane, t)
            rows = [] if players == () else [
                offer.rows for offer in self._offers(lane, u, [*self._lately(max(1, self.options.no_repeat), lane), own], pace, players=players)]
            if sum(map(len, rows)):
                total += float(self._best_key(np.concatenate(rows), sounding)[0].max())
        return COMPANY * total / 2

    def _groove(self, s: np.ndarray, beats: int, last: PartPiece | None) -> np.ndarray:
        """What the difference of the drums at s from those just played (`last`) costs, beat by beat over two bars."""
        row, had = (self.row, min(self.run, 2 * BAR)) if last is None else (last.row, last.beats)       # (none yet: the starting song's)
        n = min(2 * BAR, beats, max(BAR, had // BAR * BAR), had)
        return self._groove_cost(row + had - n, s, n)

    def _groove_cost(self, row: int, s: np.ndarray, beats: int) -> np.ndarray:
        return -GROOVE_COST * self.material.groove_apart(row, s, beats)

    def _loud_edge(self, s: np.ndarray, source: str = "voice") -> np.ndarray:
        """dB of the voice, or of an instrument, at the start of the beats s above `EDGE_QUIET` (0: quiet enough; past the end
        of all: 0)."""
        edge = self.material.edge[source]
        return np.where(s < len(edge), np.maximum(edge[np.minimum(s, len(edge) - 1)] - EDGE_QUIET, 0), 0)

    def why_not(self, piece: PartPiece) -> str:
        """Why there can be no other piece in the place of this one ("": there can)."""
        if self.options.mix != "patchwork":
            return "in a handover the four parts of a song come together"
        if piece.lane in self.own:
            return "here the song that the walk is like plays itself"
        return "the walk starts with this song" if piece.at < 1e-9 else ""

    def another(self, old: PartPiece, avoid: Iterable[int] = ()) -> PartPiece | None:
        """Another piece for the place of `old`, as long as it, that fits what sounds there; the plan is not changed. `avoid`:
        songs (track ids) not to take, those tried before. None if nothing fits. The rest of the walk stays as it was, its beats
        too, and would be planned on the same: the draw has a seed of its own."""
        if self.why_not(old):
            return None
        m, lane, n = self.material, old.lane, old.beats
        a, pace, kind = old.on, self._pace(old.on, n), self.lanes[lane]
        avoid = {int(t) for t in avoid} | {old.track_id}
        near: list = [p for other in self.plan.lanes.values() for p in other.pieces
                      if p.at < old.at + old.length + 1e-6 and p.at + p.length > old.at - 1e-6]
        # Nor the songs that sound then or next to it, unless no others are left, or where few are wanted and the lane has played them.
        beside, not_these = (m.name[np.isin(m.track_ids, list(ids))].tolist() for ids in ({p.track_id for p in near}, avoid))
        before = next((p for p in reversed(self.plan.lanes[lane].pieces) if p.at < old.at), None)
        if lane != "rest":
            beside = [name for name in beside if not self._may_return(name, lane)]
        meanwhile = self._meanwhile(near, lane, a, n)
        sounding = notes = own = None
        rows = self.carried[a:a + n]
        if lane == "rest":                                      # it follows the others, already chosen
            sounding, own = self._others(near, a, n), self._harmony(n, self.guide.players(lane, a))
            notes = both(self._under_the_others(near, a, n), self._chords_wished(a, n))
            rows = np.concatenate([np.zeros(0, int), *(np.arange(p.row, p.row + p.beats)[max(0, a - p.on):a + n - p.on] for p in meanwhile)])
        elif not kind.beside:
            own = None if before is None else lambda _, s: self._groove(s, n, before)
        else:
            sounding, notes = self.sounding[a:a + n], both(self._on_the_rest(a, n), hears(self, lane, a, n, near, everybody=True))
            own = together(self._edges(n) if kind.tune else None, keeps_time(self, lane, a, n, near))
        extra = together(own, self._beside(rows, n), self._whole_notes(n) if kind.notes else None, self._known_songs(lane),
                         *self.guide.costs(lane, a, n))
        kept = self.rng, self.recent
        self.rng, self.recent = np.random.default_rng([self.options.seed, old.row, len(avoid)]), beside + not_these
        try:
            solo = self.guide.brings(a) if lane == "rest" and a in self.guide.solos else ()
            found = self._asked(lane, a, n, lambda players: self._choose(lambda recent: self._led_by(solo, n, self._offers(
                lane, n, self._lately(recent), pace, meanwhile, ("rest",) if solo else players, a % BAR)), pace, sounding, extra=extra, notes=notes,
                recents=(len(beside) + len(not_these), len(not_these))))
        finally:
            self.rng, self.recent = kept
        if found is None:
            return None
        row, up = found.row, found.up
        new = self._make(lane, row, n, a, up, found.agreement, found.source)
        self.played[lane][row:row + n] = True
        self.home[lane].add(int(m.name[m.song[row]]))
        if lane == "rest":
            self.sounding[a:a + n] = turned(m.chances[row:row + n], up)
            self.playing[a:a + n] = moved(m.sounding_notes(found.source)[row:row + n], up)
            self.carried[a:a + n] = np.arange(row, row + n)
            for p in near:                                      # they were chosen beside another
                if self.lanes[p.lane].beside and not np.isnan(p.distance):
                    p.distance = p.join = 1 - self._agreement(p)
        if self.last.get(lane) is old:
            self.last[lane] = new
        self.harmony = [new if p is old else p for p in self.harmony]
        self._late = deque((new if p is old else p for p in self._late), self._late.maxlen)
        return new

    def _agreement(self, p: PartPiece) -> float:
        """How well the chords of a piece agree with the rest's, as they are now."""
        return self._agrees(p.row, p.up, self.sounding[p.on:p.on + p.beats])

    def _agrees(self, row: int, up: int, sounding: np.ndarray) -> float:
        """The same of a passage as long as these chords."""
        sounding, start, found = turned(sounding, -up).astype(np.float32), np.array([row]), np.empty(1, np.float32)
        _agree(self.material.chances, start, _weights(self.material.chord, start, len(sounding)), sounding,
               _weights(sounding.argmax(1).astype(np.int64), np.array([0]), len(sounding))[0], found)
        return float(found[0])

    def _others(self, pieces: Iterable[PartPiece], a: int, n: int) -> np.ndarray:
        """(n, chords): what the lanes beside the harmony play from the walk's beat a, on the whole; where none does, what the
        harmony did."""
        m, total, count = self.material, np.zeros((n, N_CHORDS), np.float32), np.zeros(n, np.float32)
        for p, row, i, j in self._over(pieces, a, n):
            total[i:j] += turned(m.chances[row:row + j - i], p.up)
            count[i:j] += 1
        return np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], self.sounding[a:a + n]).astype(np.float32)

    def _under_the_others(self, pieces: Iterable[PartPiece], a: int, n: int
                          ) -> Callable[[str, np.ndarray, int], np.ndarray] | None:
        """How well the notes that the lanes beside the harmony play from the walk's beat a fit those of another piece for it."""
        m = self.material
        over = [(m.notes[p.source], np.array([row]), i, j - i, p.up) for p, row, i, j in self._over(pieces, a, n)
                if p.source in m.notes]
        if not over:
            return None
        # (the rest moved up by r is to them as they are, moved down by r, to the rest)
        return lambda source, rows, up: sum(beats * fits(notes, row, m.sounding_notes(source), rows + i, beats, was - up)
                                            for notes, row, i, beats, was in over) / sum(beats for *_, beats, _ in over)

    def _over(self, pieces: Iterable[PartPiece], a: int, n: int) -> Iterator[tuple[PartPiece, int, int, int]]:
        """What the lanes beside the harmony play in the n beats from the walk's beat a: the piece, its row there, from which of these
        beats and to which."""
        for p in pieces:
            k = p.on - a
            i, j = max(0, k), min(n, k + p.beats)
            if self.lanes[p.lane].beside and j > i:
                yield p, p.row + i - k, i, j

    # --- handover ---------------------------------------------------------------------------

    def _stays(self, first: bool) -> range:
        """How many beats a song may play before the next one enters; the starting one may leave sooner."""
        return range(max(BAR, self.unit // 2 // BAR * BAR) if first else self.unit, 2 * self.unit + 1, BAR)

    def _hand(self) -> list[PartPiece]:
        """The song that plays, to where the next one takes each lane from it."""
        m, u, change = self.material, self.unit, self.change
        if self.limit is not None and min(self.ends.values()) >= self.limit:
            self.ended = True
            return []
        first = not self._incoming
        if first:
            self._incoming = {lane: (self.row, 0, 0, float("nan")) for lane in self.lanes}
            self._at = 0                                        # the beat at which the song playing entered
        row, up = self._incoming["drums"][:2]
        song = m.song[row]
        best = None
        for stay in self._stays(first):
            a = row + stay
            if a + change + BAR > m.offsets[song + 1] or not m.audible[a:a + change + BAR].all():
                break
            pace, whole = self._own_pace(a, change), 2 * u + change + 2 * BAR
            found = self._choose(lambda recent, pace=pace, whole=whole: self._whole(whole, recent, pace), pace,
                                 turned(m.chances[a:a + change], up), extra=self._beside(np.arange(a, a + change), whole))
            if found is not None and (best is None or found.value > best[0].value):
                best = found, stay
        new = []
        if best is None:                                        # to the end of what this song can play
            self.ended = True
            stays = {}
            for lane in self.lanes:
                r, _, at, _ = self._incoming[lane]
                left = int(m.offsets[song + 1]) - r
                silent = np.flatnonzero(~m.audible[r:r + left])
                stays[lane] = min(int(silent[0]) if len(silent) else left, 2 * u + self._at - at + change)
            if self.follows:
                self._pass_on(row, max(self._incoming[lane][2] + n for lane, n in stays.items()))
            for lane, n in stays.items():
                r, k, at, agreement = self._incoming[lane]
                if n > 0 and (self.limit is None or at < self.limit):
                    new.append(self._piece(lane, r, n, k, agreement))
            return new
        found, stay = best
        to, turn, agreement = found.row, found.up, found.agreement
        self._heard(to)
        a, at = row + stay, self._at + stay
        # The voice changes hands where both are quiet, in the second half of the change or the bar after it.
        k = np.arange(change // 2, change + min(BAR, change // 4) + 1)
        loud = self._loud_edge(a + k) + self._loud_edge(to + k)
        offsets = {"drums": 0, "bass": change // 4, "rest": change // 2,
                   "voice": int(k[np.argmin(loud + 0.3 * np.abs(k - 0.85 * change))])}
        if self.follows:
            self._pass_on(row, at + max(change, offsets["voice"]), at, to)
        for lane in self.lanes:
            r, s, entered, agreed = self._incoming[lane]
            if self.limit is None or entered < self.limit:
                new.append(self._piece(lane, r, at + offsets[lane] - entered, s, agreed))
            self._incoming[lane] = (to + offsets[lane], turn, at + offsets[lane], agreement)
        # The drums' entry is where the song starts to play.
        self._at = at
        return new

    def _pass_on(self, row: int, until: int, at: int | None = None, to: int = 0) -> None:
        """The walk's beats up to `until`: those of the song that plays, which entered with `row` at the beat `_at`; from the beat
        `at` on they pass to those of the next one, which enters with `to`, a little further each beat of the change."""
        k = np.arange(len(self.plan.grid) - 1, until)
        beats, share = np.zeros(len(k)), np.zeros(len(k))
        if at is not None and len(k):
            start, end = max(at, int(k[0])), at + self.change       # (the change before may have reached this one)
            share = np.clip((k - start + 0.5) / max(end - start, 1), 0, 1)
        for first, entered, part in ((row, self._at, 1 - share), (to, at, share)):
            has = part > 0
            beats[has] += part[has] * np.log2(self._beats_of(first + k[has] - (entered or 0)))
        self._go_on(2.0 ** beats)
        self._see_the_end(0, self._own_pace(row, self.change))


@dataclass
class Recorded:
    """A walk as it was saved: its plan, which does not grow."""
    plan: PartsPlan
    options: WalkOptions
    ended: bool = True


def copied(plan: PartsPlan) -> PartsPlan:
    """The plan as it is now, for whoever works on it while the walk grows."""
    return PartsPlan({part: dataclasses.replace(lane, pieces=list(lane.pieces)) for part, lane in plan.lanes.items()}, plan.beat,
                     dict(plan.rests), None if plan.grid is None else list(plan.grid), plan.ends, plan.wishes, plan.told, plan.solos, plan.did)


def songs_lacking(m: Material, pool: Iterable[int] | None = None) -> str:
    """Why the other songs (of the pool) cannot be mixed, in words."""
    among = np.ones(len(m.track_ids), bool) if pool is None else np.isin(m.track_ids, [int(t) for t in pool])
    apart, bars = int((among & ~m.ready).sum()), int((among & m.ready & ~m.songs()).sum())
    return " and ".join(t for t in (f"{apart} are not separated into parts" if apart else "",
                                    f"{bars} have no clear bars of four beats" if bars else "") if t) or "all there are"


def player(piece: PartPiece, names: Mapping[str, str]) -> str:
    """The part or instrument that plays a piece, for people; nothing if its lane is named (`lane_names`) after it."""
    return "" if not others_may(piece.lane, names) and (piece.lane not in FOUR or piece.source == FOUR[piece.lane].part) else source_label(piece.source)


def describe(plan: PartsPlan, label: Callable[[int], str]) -> str:
    """The walk as text: what each lane plays, piece by piece."""
    def clock(t):
        return f"{int(t // 60)}:{int(t % 60):02d}"
    lines, kinds = [f"{len(plan.pieces)} pieces from {len(plan.songs())} songs"], plan.kinds
    for p in plan.pieces:
        key = f", {p.up:+d}" if p.up else ""
        agreed = "" if np.isnan(p.distance) else f"   (agreement {1 - p.distance:.2f})"
        who = p.lane if p.source == kinds[p.lane].part and not kinds[p.lane].role else f"{p.lane} ({p.source})"
        back = "" if p.of < 0 else f"   {'as' if p.like == 1 else 'like'} at {clock(plan.when(p.of))}"
        lines.append(f"{clock(p.at)}  {who}: {label(p.track_id)} @ {clock(p.start)}, {p.beats} beats{key}{agreed}{back}")
    return "\n".join(lines)


# --- recipes --------------------------------------------------------------------------------

def to_recipe(plan: PartsPlan, options: WalkOptions, tracks: Mapping[int, object], space: str = "", pool: str = "") -> dict:
    """The walk as JSON-ready data, a walk's recipe (`walk.to_recipe`) whose pieces say their lane and hold their beats in
    their song, so that it plays the same whatever later analyses say."""
    data = walk_recipe(ShadowPlan(plan.track_id, options), options, tracks, space, pool)
    for p in plan.pieces:
        data["pieces"].append({
            **song_data(p.track_id, tracks),
            "lane": p.lane, "source": p.source, "at": p.at, "length": p.length, "up": p.up, "bend": p.bend, "gain_db": p.gain_db,
            "agreement": None if np.isnan(p.distance) else 1 - p.distance, "fade": list(p.fade), "marks": list(p.marks),
            **({"turn": [list(point) for point in p.turn]} if p.turn else {}),
            **({"of": p.of, "like": None if np.isnan(p.like) else p.like} if p.of >= 0 else {})})
    like = {"like": song_data(plan.wishes.like.track_id, tracks)} if plan.wishes.like else {}
    wished = {"wishes": plan.wishes.to_data(), **like, "told": [dataclasses.asdict(told) for told in plan.told],
              "solos": [list(solo) for solo in plan.solos]} if plan.wishes.rows or plan.wishes.length or like else {}
    return data | {"beat": plan.beat, "grid": plan.grid, "track_id": plan.track_id, "length": plan.length, "ends": plan.ends,
                   "start": song_data(plan.track_id, tracks)} | wished


def _wishes_of(data: dict, find: Callable[[dict], int]) -> Wishes:
    """A recipe's wishes; the song that they are like is known here by another number."""
    wishes = wishes_from(data.get("wishes"))
    tid = find(data["like"]) if wishes.like and "like" in data else -1
    return dataclasses.replace(wishes, like=dataclasses.replace(wishes.like, track_id=tid) if wishes.like and tid >= 0 else None)


def from_recipe(data: dict, emb, tracks: Mapping[int, object], parts) -> tuple[PartsPlan, list[str]]:
    """A recipe's walk, and the labels of its songs that cannot play (not in the library or the space, or without the part or
    instrument that is wanted: `parts`, the `PartsStore`), whose pieces are left out: their lanes rest there."""
    options = recipe_options(data)
    if options.mix not in FORMS:
        raise ValueError("not a walk that mixes parts")
    kinds = lanes_of(options)
    lanes: dict[str, list[PartPiece]] = {lane: [] for lane in kinds}
    whole = PartsPlan({}, float(data["beat"]), dict.fromkeys(kinds, float(data.get("length", 0.0))), data.get("grid"),
                      bool(data.get("ends")), _wishes_of(data, finder(tracks)), tuple(Told(**told) for told in data.get("told") or []),
                      tuple((float(a), float(b), str(who)) for a, b, who in data.get("solos") or []))
    missing: dict[str, None] = {}
    find = finder(tracks)
    for d in data.get("pieces", []):
        tid = find(d)
        source = d.get("source") or kinds[d["lane"]].part
        if tid not in emb or not parts.has(tid, source):
            missing[d.get("label", d.get("path", ""))] = None
            continue
        marks = tuple(float(v) for v in d["marks"])
        apart = float("nan") if d.get("agreement") is None else 1 - float(d["agreement"])
        on = whole.beat_at(float(d["at"]))
        lanes[d["lane"]].append(PartPiece(
            float(d["at"]), float(d["length"]), tid, marks[0], float(d["gain_db"]), apart, apart,
            source_length=marks[-1] - marks[0], fade=tuple(float(v) for v in d["fade"]), lane=d["lane"], on=on,
            row=emb.segment_at(tid, marks[0] + 1e-6), beats=len(marks) - 1, up=int(d["up"]), bend=float(d["bend"]),
            marks=marks, laid=whole.laid(on, len(marks) - 1), source=source,
            turn=tuple((float(at), float(db)) for at, db in d.get("turn") or ()), of=int(d.get("of", -1)),
            like=float("nan") if d.get("like") is None else float(d["like"])))
    start = find(data["start"]) if "start" in data else -1
    if start < 0:
        start = next((p.track_id for p in lanes["rest"]), int(data.get("track_id", -1)))
    whole.lanes = {lane: ShadowPlan(start, options, sorted(pieces, key=lambda p: p.at), kinds[lane].fade) for lane, pieces in lanes.items()}
    return whole, list(missing)
