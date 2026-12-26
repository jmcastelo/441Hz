"""Walks that mix parts (M45): the drums, the bass, the rest and the voice of different songs playing together.

A walk (`walk.py`) is a chain of jumps from song to song. Here there are four chains, one a part (a *lane*), over one
steady beat, and at every moment they must agree. Two forms:

- **patchwork**: each lane goes from song to song by itself, and they change at different moments. The *rest* leads the
  harmony, as it has the most chords in it: a piece of it follows the one before by the chord that was due. The bass and the
  voice are chosen to agree with what the rest plays meanwhile, the drums to keep the groove of the drums before them;
- **handover**: one song at a time; the next one comes in lane by lane, drums, bass, rest and voice, where its chords agree
  best with those of the song that leaves.

**What can be played** (`Material`): songs separated into parts, whose bars have four beats and are known. Every piece starts
on the first beat of a bar and lasts whole bars (in a handover the lanes of a song enter inside a bar or two).

**Agreement.** With p_b(c) the chance of chord c at beat b (`analysis.harmony`), a piece moved up by r semitones and the
chords q that sound agree at a beat by Σ_c q_b(c) · p_b(c − r); over the piece as in the search by chords
(`analysis.same_chords`): every chord weighs the same, and the lower of the two sides' means counts. A piece is worth

    agreement − 0.05 · |log₂(d/d₀)| / log₂ 1.12 − 0.015 · |r|

with d its beat and d₀ the walk's: bending it costs a little. In a patchwork the bass and the voice are compared with the *notes*
of the rest too, `NOTES` times how well they fit (`analysis.note_fit`): two parts on the same chord may still play a semitone
beside each other. The rest also looks ahead: among its best next pieces
one is preferred that a bass and a voice of the library agree with. Alone, that would choose music that stays on one chord,
as anything agrees with it; so few changes of chord cost. Left out are pieces that would be stretched or moved by more
than the options allow, those in which the part does not play, and songs heard lately.

**Tuning.** Records are not all tuned alike: a piece is also moved by the difference, a fraction of a semitone.

A walk grows while it plays (`PartsWalk.more`) and is the same however it is grown; the same seed gives the same walk.
How it was tried: New ideas §13.10 and §13.19. No Qt.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .analysis.harmony import N_CHORDS, Chords
from .analysis.note_fit import fits, moved, played
from .analysis.parts import FLOOR, PLAYS, STEP, over_beats, relative_db, song_power
from .analysis.same_chords import _weights
from .features.part_notes import PITCHED, part_classes
from .config import FeatureConfig
from .parts import PARTS
from .shadow import Piece, ShadowPlan, _meta
from .walk import WalkOptions, finder, pick, recipe_options
from .walk import to_recipe as walk_recipe

FORMS = ("patchwork", "handover")
BAR = 4                     # beats: the only bars mixed
SURE = 0.7                  # how sure a bar's first beat must be for a piece to start there
STRETCH_COST = 0.05         # what a beat 12 % longer or shorter takes from the agreement
KEY_COST = 0.015            # what each semitone takes from it
NOTES = 0.25                # patchwork: what the fit of the notes (−1 to 1) weighs beside the agreement of the chords
GROOVE_COST = 0.6           # patchwork: what a typical difference in groove costs the drums
EDGE_COST = 0.006           # what each dB of the voice where it is cut costs it, above `EDGE_QUIET`
EDGE_QUIET = -40.0
TEMPERATURE = 0.03          # variety: picks this much worse than the best are some three times rarer
GAIN_LIMIT = 10.0           # dB a part is made louder or quieter to match the start's
SONG_GAIN_LIMIT = 14.0      # the same for a whole song (handover)
NEEDS = {                   # the share of a piece's beats in which its part must play, and its mean level (dB beside the song)
    "drums": (0.95, -24.0), "bass": (0.9, -26.0), "rest": (0.9, -20.0), "voice": (0.65, -20.0)}
SOLID = {"drums": (0.9, -26.0), "bass": (0.9, -26.0), "rest": (0.9, -22.0)}     # a song handed over to; it need not sing
LONG = {"drums": 2, "bass": 1, "rest": 2, "voice": 1}               # patchwork: a lane's pieces, in piece lengths
FIRST = {"drums": 1.0, "bass": 1.5, "rest": 2.0, "voice": 2.5}      # where it first leaves the starting song
FADES = {"drums": 0.03, "bass": 0.06, "rest": 0.08, "voice": 0.08}      # s, the crossfades of each lane
LOOK = 8                    # patchwork: the rest's best next pieces, looked at for the company they would find
DULL_COST = 0.1             # what a piece on a single chord costs the rest, as anything would agree with it; less with more,
                            # and nothing from the mean of the songs on (`Material.usual`)
COMPANY = 1.0               # what the agreement of that company weighs beside the rest's own
FADE_OUT = 2 * BAR          # beats a walk of a set length fades over at its end
JOIN = 4                    # patchwork, the rest: beats played and beats due compared at a join


class Unfit(ValueError):
    """The song a walk should start from cannot be mixed; the message says why."""


@dataclass
class PartPiece(Piece):
    """A piece of one part. `distance` and `join` are 1 − its agreement (NaN: nothing to agree with)."""
    lane: str = ""                      # the part
    row: int = -1                       # its first beat (a row of the space)
    beats: int = 0
    up: int = 0                         # semitones it is moved up
    bend: float = 0.0                   # what its pitch is moved by in all, the tuning included
    marks: tuple[float, ...] = ()       # its beats in its song (s), and where the last ends: laid on the walk's beat


@dataclass
class PartsPlan:
    """What a walk plays: a plan for each lane, all on the walk's own time."""
    lanes: dict[str, ShadowPlan]
    beat: float = 0.5                   # s
    rests: dict[str, float] = field(default_factory=dict)       # how far (s) a lane whose last pieces were removed is planned

    @property
    def track_id(self) -> int:
        return self.lanes["rest"].track_id

    @property
    def pieces(self) -> list[PartPiece]:
        """Every lane's pieces, as they start."""
        return sorted((p for lane in self.lanes.values() for p in lane.pieces), key=lambda p: (p.at, PARTS.index(p.lane)))

    @property
    def length(self) -> float:
        """How far (s) every lane is planned."""
        return min(self.end(part) for part in self.lanes)

    def end(self, part: str) -> float:
        last = self.lanes[part].pieces[-1:]
        return max([self.rests.get(part, 0.0), *(p.at + p.length for p in last)])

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
        found = {part: lane.piece_at(t) for part, lane in self.lanes.items()}
        return {part: p for part, p in found.items() if p is not None}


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
    level: np.ndarray                   # (beats, 4) dB of each part beside its song
    edge: np.ndarray                    # dB of the voice at the beat's start
    groove: np.ndarray                  # (beats, d) in typical distances
    loud: np.ndarray                    # (songs,) dB
    tuning: np.ndarray                  # (songs,) semitones away from A = 440 Hz
    ready: np.ndarray                   # (songs,) separated, its chords known
    titles: list = field(default_factory=list)      # (artist, title without its version): two versions count as one song
    notes: dict[str, np.ndarray] = field(default_factory=dict)      # part -> (beats, 12) `note_fit.classes`; without: chords only

    def __post_init__(self):
        n = len(self.times)
        self.rest_plays = played(self.notes["rest"]) if "rest" in self.notes else np.zeros(n, np.int64)
        self.song = np.repeat(np.arange(len(self.track_ids)), np.diff(self.offsets))
        self.chord = self.chances.argmax(1).astype(np.int64)
        self.ends = np.append(self.times[1:], 0.0)                  # where each beat ends: at the next, or by its length
        last = np.asarray(self.offsets[1:], int) - 1
        last = last[last >= 0]
        self.ends[last] = self.times[last] + self.durations[last]
        self.first = (self.place == 0) & (self.group == BAR) & (self.sure > SURE) & self.audible & self.ready[self.song]
        self._quiet = np.concatenate([[0], np.cumsum(~self.audible)])
        self._level = np.concatenate([np.zeros((1, len(PARTS))), np.cumsum(self.level, 0, np.float64)])
        self._plays = np.concatenate([np.zeros((1, len(PARTS)), int), np.cumsum(self.level > PLAYS, 0)])
        change = np.concatenate([[0], np.cumsum(np.diff(self.chord) != 0)]) if n else np.zeros(0, int)
        self._changes = change                                      # changes of chord up to each beat
        known = self.ready[self.song] & self.audible
        self.usual = max(16 * float(np.diff(change)[known[1:]].mean()), 1.0) if known[1:].any() else 1.0    # in 16 beats
        self._windows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.groove = np.asarray(self.groove, np.float32).reshape(n, -1)
        if not self.titles:
            self.titles = [("", f"#{t}") for t in self.track_ids]
        # The same number for the versions of a song (by one artist).
        names: dict = {}
        self.name = np.array([names.setdefault(tuple(t), len(names)) for t in self.titles], int)

    def windows(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The rows where a piece of n beats may start, and the mean beat of each such piece."""
        if n not in self._windows:
            s = np.flatnonzero(self.first)
            s = s[s + n <= self.offsets[self.song[s] + 1]]
            s = s[self._quiet[s + n] == self._quiet[s]]
            self._windows[n] = s, (self.ends[s + n - 1] - self.times[s]) / n
        return self._windows[n]

    def plays(self, s: np.ndarray, n: int, part: str) -> np.ndarray:
        """The share of the n beats from each of s in which the part plays."""
        j = PARTS.index(part)
        return (self._plays[s + n, j] - self._plays[s, j]) / n

    def mean_level(self, s: np.ndarray, n: int, part: str) -> np.ndarray:
        j = PARTS.index(part)
        return (self._level[s + n, j] - self._level[s, j]) / n

    def dull(self, s: np.ndarray, n: int) -> np.ndarray:
        """0–1 for the n beats from each of s: 1 on a single chord, 0 where it changes as often as in most music."""
        return np.maximum(0, 1 - (self._changes[s + n - 1] - self._changes[s]) * 16 / n / self.usual)

    def part_db(self, row: int, n: int, part: str) -> float:
        """How loud (dB) a part is while it plays in the n beats from `row`; NaN if it does not."""
        i = self.song[row]
        v = self.level[row:row + n, PARTS.index(part)]
        v = v[v > PLAYS]
        return float(10 * np.log10(np.mean(10 ** (v / 10))) + self.loud[i]) if len(v) else float("nan")

    def songs(self, pool: Iterable[int] | None = None) -> np.ndarray:
        """(songs,) those that have a place for a piece of four bars (in the pool)."""
        ok = np.zeros(len(self.track_ids), bool)
        ok[self.song[self.windows(4 * BAR)[0]]] = True
        return ok if pool is None else ok & np.isin(self.track_ids, [int(t) for t in pool])


def read_material(emb, tracks: Mapping[int, object], chords: Mapping[int, tuple[np.ndarray, Chords]], parts, bars,
                  groove: np.ndarray, tuning: Mapping[int, float], cfg: FeatureConfig) -> Material:
    """The material of a space: `chords` as `ChordBook.songs` gives them, `parts` the `PartsStore`, `bars` as
    `Walker.bars`, `groove` each beat's percussive coordinates over their typical distance, `cfg` the analysis whose beats
    the notes of the parts follow. A song whose notes have not been read is judged by its chords alone."""
    n = int(emb.offsets[-1])
    chances, level = np.zeros((n, N_CHORDS), np.float32), np.full((n, len(PARTS)), FLOOR, np.float32)
    edge, loud = np.full(n, FLOOR, np.float32), np.zeros(len(emb.track_ids))
    ready = np.zeros(len(emb.track_ids), bool)
    notes = {part: np.zeros((n, 12), np.uint8) for part in PITCHED}
    with ThreadPoolExecutor(4) as pool:                 # (most of it is unpacking files, which runs side by side)
        found = list(pool.map(lambda t: part_classes(parts, int(t), cfg, len(range(n)[emb.rows(int(t))])), emb.track_ids))
    for i, tid in enumerate(emb.track_ids):
        rows, song = emb.rows(int(tid)), chords.get(int(tid))
        if song is None or len(song[1].chances) != rows.stop - rows.start or rows.stop == rows.start:
            continue
        try:
            levels = parts.levels(int(tid))
        except (OSError, ValueError):                   # removed meanwhile, or damaged
            continue
        power = song_power(levels)
        if not power > 0:
            continue
        times = np.asarray(emb.times[rows], float)
        chances[rows], ready[i], loud[i] = song[1].chances, True, 10 * np.log10(power)
        level[rows] = over_beats(levels, times, emb.durations[rows]).T
        for part, v in (found[i] or {}).items():
            notes[part][rows] = v
        at = np.clip(np.round(times / STEP).astype(int), 0, levels.shape[1] - 1)      # 0.1 s to either side
        edge[rows] = relative_db((levels[PARTS.index("voice")][at] + levels[PARTS.index("voice")][np.maximum(at - 1, 0)]) / 2,
                                 power)
    place, group, sure = bars
    titles = [_meta(tracks[int(t)]) if int(t) in tracks else ("", f"#{t}") for t in emb.track_ids]
    return Material(np.asarray(emb.offsets, int), np.asarray(emb.track_ids), np.asarray(emb.times, float),
                    np.asarray(emb.durations, float), ~np.asarray(emb.silent, bool), chances, place, group, sure, level, edge,
                    groove, loud, np.array([float(tuning.get(int(t), 0.0) or 0.0) for t in emb.track_ids]), ready, titles, notes)


def turned(chances: np.ndarray, up: int) -> np.ndarray:
    """Chances of chords, moved up by `up` semitones."""
    return np.concatenate([np.roll(chances[:, :12], up, 1), np.roll(chances[:, 12:24], up, 1), chances[:, 24:]], 1)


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


class PartsWalk:
    """A walk in progress. `plan` is what it plays so far; `more` goes on. Its times are beats times `plan.beat`.

    Of the options (`WalkOptions`): `mix` the form, `piece` how long a part (patchwork) or a song (handover) stays, rounded
    to bars; in a patchwork the rest and the drums stay twice as long. `mix_keys` the most semitones a piece is moved,
    `mix_stretch` the most its beat may differ, `mix_beat` the walk's (0: the start's own), `no_repeat` how many of the last pieces'
    songs are left out, `variety`, `seed`. The others are not used. With `seconds` the walk ends there, at the nearest
    bar, every lane together, faded over its last bars."""

    def __init__(self, material: Material, row: int, options: WalkOptions, pool: Iterable[int] | None = None,
                 seconds: float | None = None):
        if options.mix not in FORMS:
            raise ValueError(f"unknown form '{options.mix}'")
        m = self.material = material
        self.options, self.rng = options, np.random.default_rng(options.seed)
        self.pool = m.songs(pool)
        song = m.song[int(row)]
        beat = options.mix_beat or float(np.median(m.durations[m.offsets[song]:m.offsets[song + 1]]))
        self.unit = max(BAR, int(round(options.piece / beat / BAR)) * BAR)          # a piece's beats
        self.change = min(self.unit, 4 * BAR)                   # handover: the beats a change takes
        self.row = row = self._start_row(int(row))
        run = np.flatnonzero(~m.audible[row:m.offsets[song + 1]])
        self.run = int(run[0]) if len(run) else int(m.offsets[song + 1] - row)      # the beats it could play on
        some = min(self.run, 8 * BAR)
        own = float(m.ends[row + some - 1] - m.times[row]) / some
        beat = options.mix_beat if options.mix_beat > 0 else own
        self.limit = None if seconds is None else max(1, int(round(seconds / beat / BAR))) * BAR       # beats
        self.ends = dict.fromkeys(PARTS, 0)                     # the beats each lane is planned for
        self.sounding = np.zeros((0, N_CHORDS), np.float32)     # the chords the rest plays (patchwork)
        self.playing = np.zeros(0, np.int64)                    # and its notes (`note_fit.played`)
        self.recent = [int(m.name[song])]
        self.played = {part: np.zeros(len(m.times), bool) for part in PARTS}
        self.last: dict[str, PartPiece] = {}
        self.ended = False
        self._closing = False                                   # patchwork: the rest has nowhere to go; the others end with it
        self.reference = {}                                     # dB each part is brought to
        for part in PARTS:
            db = m.part_db(row, some, part)
            if np.isnan(db):                                    # it does not play there: as loud as it is in most songs
                level = m.level[m.audible & (m.level[:, PARTS.index(part)] > PLAYS), PARTS.index(part)]
                db = float(np.median(level) + m.loud[song]) if len(level) else float(m.loud[song])
            self.reference[part] = db
        tid = int(m.track_ids[song])
        self.plan = PartsPlan({part: ShadowPlan(tid, options, crossfade=FADES[part]) for part in PARTS}, beat)
        self._incoming: dict[str, tuple[int, int, int, float]] = {}     # handover: lane -> its (row, up, beat it enters, agreement)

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
    def time(self) -> float:
        """How far (s) every lane is planned."""
        return min(self.ends.values()) * self.plan.beat

    def more(self, seconds: float, cancelled: Callable[[], bool] | None = None, extend: bool = True) -> list[PartPiece]:
        """Plan at least `seconds` more and add the new pieces to `plan` (unless not `extend`: then whoever plays it
        does); returns them. A lane may be planned further than the others."""
        goal, new = self.time + seconds, []
        step = self._patch if self.options.mix == "patchwork" else self._hand
        while self.time < goal - 1e-9 and not self.ended:
            if cancelled is not None and cancelled():
                break
            new += step()
        if self.limit is not None and min(self.ends.values()) >= self.limit:
            self.ended = True
        if extend:
            self.plan.extend(new)
        return new

    def _piece(self, part: str, row: int, beats: int, up: int = 0, agreement: float = float("nan")) -> PartPiece:
        """The lane's next piece, cut short where the walk ends."""
        if self.limit is not None:
            beats = min(beats, self.limit - self.ends[part])
        piece = self._make(part, row, beats, self.ends[part], up, agreement)
        self.played[part][row:row + beats] = True
        self.ends[part] += beats
        self.last[part] = piece
        return piece

    def _make(self, part: str, row: int, beats: int, at: int, up: int, agreement: float) -> PartPiece:
        """The piece of `beats` beats from `row`, at the walk's beat `at`."""
        m, d = self.material, self.plan.beat
        fade = (0.0, 0.0)
        if self.limit is not None:
            last = min(FADE_OUT, self.limit)
            if at + beats > self.limit - last:
                fade = tuple((b - self.limit + last) / last for b in (at, at + beats))
        song = m.song[row]
        start = m.song[self.row]
        up = 0 if part == "drums" else up
        bend = 0.0 if part == "drums" else float(up + m.tuning[start] - m.tuning[song])
        if song == start:
            gain = 0.0
        elif self.options.mix == "handover":                    # one gain for the whole song: its own balance
            gain = float(np.clip(m.loud[start] - m.loud[song], -SONG_GAIN_LIMIT, SONG_GAIN_LIMIT))
        else:
            db = m.part_db(row, beats, part)
            gain = 0.0 if np.isnan(db) else float(np.clip(self.reference[part] - db, -GAIN_LIMIT, GAIN_LIMIT))
        marks = (*m.times[row:row + beats].tolist(), float(m.ends[row + beats - 1]))
        return PartPiece(at * d, beats * d, int(m.track_ids[song]), marks[0], gain, 1 - agreement, 1 - agreement,
                         source_length=marks[-1] - marks[0], fade=fade, lane=part, row=int(row), beats=int(beats), up=int(up),
                         bend=bend, marks=marks)

    # --- choosing ---------------------------------------------------------------------------

    def _allowed(self, s: np.ndarray, beat: np.ndarray, n: int, needs: Mapping[str, tuple[float, float]], recent: int
                 ) -> np.ndarray:
        """Which windows of n beats may be played: stretch, songs, and the parts that must play."""
        m, o = self.material, self.options
        ok = np.abs(np.log2(beat / self.plan.beat)) <= np.log2(1 + max(o.mix_stretch, 0.0)) + 1e-3
        ok &= self.pool[m.song[s]]
        if recent:
            ok &= ~np.isin(m.name[m.song[s]], self.recent[-recent:])
        ok = np.flatnonzero(ok)
        for part, (share, level) in needs.items():
            t = s[ok]
            ok = ok[(m.plays(t, n, part) >= share) & (m.mean_level(t, n, part) >= level)]
            heard = np.concatenate([[0], np.cumsum(self.played[part])])
            ok = ok[heard[s[ok] + n] == heard[s[ok]]]
        return ok

    def _choose(self, n: int, needs, sounding: np.ndarray | None, before: int = 0, extra=None, notes=None,
                company: Callable[[int, int], float] | None = None, recents: tuple[int, ...] | None = None
                ) -> tuple[int, int, float, float] | None:
        """(row, semitones, agreement, value) of the piece of n beats that fits best what sounds, `sounding`, from
        `before` beats before the piece; picked among the best `variety` songs. `extra(rows)` adds to their value and
        `notes(rows, semitones)` to that of each key (see `_best_key`). `company(row, semitones)` adds to the
        value of the `LOOK` best. Songs heard lately come back if nothing
        else is left, all but the last. None if nothing can be played."""
        m, o = self.material, self.options
        s, beat = m.windows(n)
        for recent in recents or dict.fromkeys((max(1, o.no_repeat), 1)):
            i = self._allowed(s, beat, n, needs, recent)
            if sounding is not None:                            # what is compared lies within the song
                a = s[i] - before
                i = i[(a >= m.offsets[m.song[s[i]]]) & (a + len(sounding) <= m.offsets[m.song[s[i]] + 1])]
            if len(i):
                break
        else:
            return None
        rows = s[i]
        value = -STRETCH_COST * np.abs(np.log2(beat[i] / self.plan.beat)) / np.log2(1.12)
        if extra is not None:
            value = value + extra(rows)
        up, agreement = np.zeros(len(rows), int), np.full(len(rows), np.nan)
        if sounding is not None and len(sounding):
            best, up, agreement = self._best_key(rows - before, sounding, None if notes is None else lambda r: notes(rows, r))
            value = value + best
        # The best place of each song, then one of the best songs.
        order = np.argsort(-value, kind="stable")
        _, once = np.unique(m.song[rows[order]], return_index=True)
        order = order[np.sort(once)][:max(1, o.variety, LOOK if company else 1)]
        if company:
            value[order] += [company(int(rows[k]), int(up[k])) for k in order]
        k = order[pick(-value[order], o.variety, self.rng, TEMPERATURE)]
        return int(rows[k]), int(up[k]), float(agreement[k]), float(value[k])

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

    def _heard(self, row: int) -> None:
        self.recent.append(int(self.material.name[self.material.song[row]]))

    # --- patchwork --------------------------------------------------------------------------

    def _patch(self) -> list[PartPiece]:
        """The next piece of the lane that is planned the least far, after the rest's where it needs its chords."""
        if not self.last:
            return self._open()
        part = min(PARTS, key=lambda p: (self.ends[p], p != "rest"))
        beats = LONG[part] * self.unit
        if self.limit is not None:
            beats = min(beats, self.limit - self.ends[part])
            if beats <= 0:
                self.ended = True
                return []
        if self._closing:
            beats = min(beats, (self.ends["rest"] - self.ends[part]) // BAR * BAR)
            if beats <= 0:
                self.ended = True
                return []
        elif part == "rest" or (part != "drums" and self.ends["rest"] < self.ends[part] + beats):
            return self._lead()
        t = self.ends[part]
        if part == "drums":
            found = self._choose(beats, {part: NEEDS[part]}, None, extra=lambda s: self._groove(s, beats))
        else:
            edges = None if part == "bass" else lambda s: -EDGE_COST * (self._loud_edge(s) + self._loud_edge(s + beats))
            found = self._choose(beats, {part: NEEDS[part]}, self.sounding[t:t + beats], extra=edges,
                                 notes=self._on_the_rest(part, t, beats))
        if found is None:                                       # nobody can play: a rest of one piece
            self.ends[part] += beats
            return []
        row, up, agreement, _ = found
        self._heard(row)
        return [self._piece(part, row, beats, up, agreement)]

    def _open(self) -> list[PartPiece]:
        """The starting song, whole, each lane for as long as `FIRST` says; the voice to where it is quiet."""
        new = []
        for part in PARTS:
            n = min(max(BAR, int(FIRST[part] * self.unit / BAR) * BAR), max(BAR, self.run // BAR * BAR))
            n = min(n, self.run)
            if part == "voice":
                near = [k for k in (n - BAR, n, n + BAR) if BAR <= k <= self.run]
                if near:
                    n = min(near, key=lambda k: float(self._loud_edge(np.array([self.row + k]))[0]) + abs(k - n) / 100)
            new.append(self._piece(part, self.row, n))
            if part == "rest":
                self._sounds(self.row, n, 0)
        return new

    def _sounds(self, row: int, beats: int, up: int) -> None:
        m = self.material
        self.sounding = np.concatenate([self.sounding, turned(m.chances[row:row + beats], up)])
        self.playing = np.concatenate([self.playing, moved(m.rest_plays[row:row + beats], up)])

    def _on_the_rest(self, part: str, t: int, beats: int) -> Callable[[np.ndarray, int], np.ndarray] | None:
        """How well the notes of a `part` fit those the rest plays in the `beats` from the walk's beat t."""
        notes = self.material.notes.get(part)
        if notes is None:
            return None
        return lambda rows, up: fits(notes, rows, self.playing[t:t + beats], np.zeros(1, int), beats, up)

    def _lead(self) -> list[PartPiece]:
        """The rest goes on elsewhere: the beats before the place against those just played, and its first against those
        that were due."""
        m, last = self.material, self.last["rest"]
        beats, end = LONG["rest"] * self.unit, last.row + last.beats
        song = m.song[last.row]
        a, b = max(int(m.offsets[song]), end - JOIN), min(int(m.offsets[song + 1]), end + JOIN)
        found = self._choose(beats, {"rest": NEEDS["rest"]}, turned(m.chances[a:b], last.up), before=end - a, extra=lambda s: -DULL_COST * m.dull(s, beats), company=self._company)
        if found is None:                                       # nothing left that could lead
            self._closing = True
            return []
        row, up, agreement, _ = found
        self._heard(row)
        self._sounds(row, beats, up)
        return [self._piece("rest", row, beats, up, agreement)]

    def _company(self, row: int, up: int) -> float:
        """What a piece for the rest is worth to the others: how well the best bass and the best voice would agree with
        its first beats."""
        m, u, total = self.material, self.unit, 0.0
        sounding = turned(m.chances[row:row + u], up)
        s, beat = m.windows(u)
        for part in ("bass", "voice"):
            i = self._allowed(s, beat, u, {part: NEEDS[part]}, max(1, self.options.no_repeat))
            if len(i):
                total += float(self._best_key(s[i], sounding)[0].max())
        return COMPANY * total / 2

    def _groove(self, s: np.ndarray, beats: int, last: PartPiece | None = None) -> np.ndarray:
        """What the difference of the drums at s from those just played (`last`) costs, beat by beat over two bars."""
        m, last = self.material, last or self.last["drums"]
        n = min(2 * BAR, beats, max(BAR, last.beats // BAR * BAR), last.beats)
        before = m.groove[last.row + last.beats - n:last.row + last.beats]
        d = [np.linalg.norm(m.groove[s + k] - before[k], axis=1) for k in range(n)]
        return -GROOVE_COST * np.mean(d, axis=0)

    def _loud_edge(self, s: np.ndarray) -> np.ndarray:
        """dB of the voice at the start of the beats s above `EDGE_QUIET` (0: quiet enough; past the end of all: 0)."""
        edge = self.material.edge
        return np.where(s < len(edge), np.maximum(edge[np.minimum(s, len(edge) - 1)] - EDGE_QUIET, 0), 0)

    def why_not(self, piece: PartPiece) -> str:
        """Why there can be no other piece in the place of this one ("": there can)."""
        if self.options.mix != "patchwork":
            return "in a handover the four parts of a song come together"
        return "the walk starts with this song" if piece.at < 1e-9 else ""

    def another(self, old: PartPiece, avoid: Iterable[int] = ()) -> PartPiece | None:
        """Another piece for the place of `old`, as long as it, that fits what sounds there; the plan is not changed. `avoid`:
        songs (track ids) not to take, those tried before. None if nothing fits. The rest of the walk stays as it was, and
        would be planned on the same: the draw has a seed of its own."""
        if self.why_not(old):
            return None
        m, part, n = self.material, old.lane, old.beats
        a = int(round(old.at / self.plan.beat))
        avoid = {int(t) for t in avoid} | {old.track_id}
        near = [p for lane in self.plan.lanes.values() for p in lane.pieces
                if p.at < old.at + old.length + 1e-6 and p.at + p.length > old.at - 1e-6]
        # Nor the songs that sound then or next to it, unless no others are left.
        beside, not_these = (m.name[np.isin(m.track_ids, list(ids))].tolist() for ids in ({p.track_id for p in near}, avoid))
        before = next((p for p in reversed(self.plan.lanes[part].pieces) if p.at < old.at), None)
        sounding = extra = notes = None
        if part == "drums":
            extra = None if before is None else lambda s: self._groove(s, n, before)
        elif part == "rest":                                    # it follows the bass and the voice, already chosen
            sounding, extra = self._others(near, a, n), lambda s: -DULL_COST * m.dull(s, n)
            notes = self._under_the_others(near, a, n)
        else:
            sounding, notes = self.sounding[a:a + n], self._on_the_rest(part, a, n)
            if part == "voice":
                extra = lambda s: -EDGE_COST * (self._loud_edge(s) + self._loud_edge(s + n))  # noqa: E731
        kept = self.rng, self.recent
        self.rng, self.recent = np.random.default_rng([self.options.seed, old.row, len(avoid)]), beside + not_these
        try:
            found = self._choose(n, {part: NEEDS[part]}, sounding, extra=extra, notes=notes,
                                 recents=(len(beside) + len(not_these), len(not_these)))
        finally:
            self.rng, self.recent = kept
        if found is None:
            return None
        row, up, agreement, _ = found
        new = self._make(part, row, n, a, up, agreement)
        self.played[part][row:row + n] = True
        if part == "rest":
            self.sounding[a:a + n] = turned(m.chances[row:row + n], up)
            self.playing[a:a + n] = moved(m.rest_plays[row:row + n], up)
            for p in near:                                      # they were chosen beside another
                if p.lane in ("bass", "voice") and not np.isnan(p.distance):
                    p.distance = p.join = 1 - self._agreement(p)
        if self.last.get(part) is old:
            self.last[part] = new
        return new

    def _agreement(self, p: PartPiece) -> float:
        """How well the chords of a piece agree with the rest's, as they are now."""
        k, found = int(round(p.at / self.plan.beat)), np.empty(1, np.float32)
        sounding, start = turned(self.sounding[k:k + p.beats], -p.up).astype(np.float32), np.array([p.row])
        _agree(self.material.chances, start, _weights(self.material.chord, start, len(sounding)), sounding,
               _weights(sounding.argmax(1).astype(np.int64), np.array([0]), len(sounding))[0], found)
        return float(found[0])

    def _others(self, pieces: Iterable[PartPiece], a: int, n: int) -> np.ndarray:
        """(n, chords): what the bass and the voice play from the walk's beat a, on the whole; where neither does, what the
        rest did."""
        m, total, count = self.material, np.zeros((n, N_CHORDS), np.float32), np.zeros(n, np.float32)
        for p, row, i, j in self._over(pieces, a, n):
            total[i:j] += turned(m.chances[row:row + j - i], p.up)
            count[i:j] += 1
        return np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], self.sounding[a:a + n]).astype(np.float32)

    def _under_the_others(self, pieces: Iterable[PartPiece], a: int, n: int) -> Callable[[np.ndarray, int], np.ndarray] | None:
        """How well the notes the bass and the voice play from the walk's beat a fit those of another piece for the rest."""
        m = self.material
        over = [(m.notes[p.lane], np.array([row]), i, j - i, p.up) for p, row, i, j in self._over(pieces, a, n) if p.lane in m.notes]
        if not over:
            return None
        # (the rest moved up by r is to them as they are, moved down by r, to the rest)
        return lambda rows, up: sum(beats * fits(notes, row, m.rest_plays, rows + i, beats, was - up)
                                    for notes, row, i, beats, was in over) / sum(beats for *_, beats, _ in over)

    def _over(self, pieces: Iterable[PartPiece], a: int, n: int) -> Iterator[tuple[PartPiece, int, int, int]]:
        """What the bass and the voice play in the n beats from the walk's beat a: the piece, its row there, from which of these
        beats and to which."""
        for p in pieces:
            k = int(round(p.at / self.plan.beat)) - a
            i, j = max(0, k), min(n, k + p.beats)
            if p.lane in ("bass", "voice") and j > i:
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
            self._incoming = {part: (self.row, 0, 0, float("nan")) for part in PARTS}
            self._at = 0                                        # the beat at which the song playing entered
        row, up = self._incoming["drums"][:2]
        song = m.song[row]
        best = None
        for stay in self._stays(first):
            a = row + stay
            if a + change + BAR > m.offsets[song + 1] or not m.audible[a:a + change + BAR].all():
                break
            found = self._choose(2 * u + change + 2 * BAR, SOLID, turned(m.chances[a:a + change], up))
            if found is not None and (best is None or found[3] > best[0][3]):
                best = found, stay
        new = []
        if best is None:                                        # to the end of what this song can play
            self.ended = True
            for part in PARTS:
                r, k, at, agreement = self._incoming[part]
                left = int(m.offsets[song + 1]) - r
                silent = np.flatnonzero(~m.audible[r:r + left])
                n = min(int(silent[0]) if len(silent) else left, 2 * u + self._at - at + change)
                if n > 0 and (self.limit is None or at < self.limit):
                    new.append(self._piece(part, r, n, k, agreement))
            return new
        (to, turn, agreement, _), stay = best
        self._heard(to)
        a, at = row + stay, self._at + stay
        # The voice changes hands where both are quiet, in the second half of the change or the bar after it.
        k = np.arange(change // 2, change + min(BAR, change // 4) + 1)
        loud = self._loud_edge(a + k) + self._loud_edge(to + k)
        offsets = {"drums": 0, "bass": change // 4, "rest": change // 2,
                   "voice": int(k[np.argmin(loud + 0.3 * np.abs(k - 0.85 * change))])}
        for part in PARTS:
            r, s, entered, agreed = self._incoming[part]
            if self.limit is None or entered < self.limit:
                new.append(self._piece(part, r, at + offsets[part] - entered, s, agreed))
            self._incoming[part] = (to + offsets[part], turn, at + offsets[part], agreement)
        # The drums' entry is where the song starts to play.
        self._at = at
        return new


@dataclass
class Recorded:
    """A walk as it was saved: its plan, which does not grow."""
    plan: PartsPlan
    options: WalkOptions
    ended: bool = True


def copied(plan: PartsPlan) -> PartsPlan:
    """The plan as it is now, for whoever works on it while the walk grows."""
    return PartsPlan({part: dataclasses.replace(lane, pieces=list(lane.pieces)) for part, lane in plan.lanes.items()}, plan.beat,
                     dict(plan.rests))


def songs_lacking(m: Material, pool: Iterable[int] | None = None) -> str:
    """Why the other songs (of the pool) cannot be mixed, in words."""
    among = np.ones(len(m.track_ids), bool) if pool is None else np.isin(m.track_ids, [int(t) for t in pool])
    apart, bars = int((among & ~m.ready).sum()), int((among & m.ready & ~m.songs()).sum())
    return " and ".join(t for t in (f"{apart} are not separated into parts" if apart else "",
                                    f"{bars} have no clear bars of four beats" if bars else "") if t) or "all there are"


def describe(plan: PartsPlan, label: Callable[[int], str]) -> str:
    """The walk as text: what each lane plays, piece by piece."""
    def clock(t):
        return f"{int(t // 60)}:{int(t % 60):02d}"
    lines = [f"{len(plan.pieces)} pieces from {len(plan.songs())} songs"]
    for p in plan.pieces:
        key = f", {p.up:+d}" if p.up else ""
        agreed = "" if np.isnan(p.distance) else f"   (agreement {1 - p.distance:.2f})"
        lines.append(f"{clock(p.at)}  {p.lane}: {label(p.track_id)} @ {clock(p.start)}, {p.beats} beats{key}{agreed}")
    return "\n".join(lines)


# --- recipes --------------------------------------------------------------------------------

def to_recipe(plan: PartsPlan, options: WalkOptions, tracks: Mapping[int, object], space: str = "", pool: str = "") -> dict:
    """The walk as JSON-ready data, a walk's recipe (`walk.to_recipe`) whose pieces say their lane and hold their beats in
    their song, so that it plays the same whatever later analyses say."""
    data = walk_recipe(ShadowPlan(plan.track_id, options), options, tracks, space, pool)
    for p in plan.pieces:
        t = tracks.get(p.track_id)
        data["pieces"].append({
            "track_id": p.track_id, "path": getattr(t, "path", ""), "label": getattr(t, "label", f"#{p.track_id}"),
            "lane": p.lane, "at": p.at, "length": p.length, "up": p.up, "bend": p.bend, "gain_db": p.gain_db,
            "agreement": None if np.isnan(p.distance) else 1 - p.distance, "fade": list(p.fade), "marks": list(p.marks)})
    return data | {"beat": plan.beat, "track_id": plan.track_id, "length": plan.length}


def from_recipe(data: dict, emb, tracks: Mapping[int, object], parts) -> tuple[PartsPlan, list[str]]:
    """A recipe's walk, and the labels of its songs that cannot play (not in the library or the space, or not separated:
    `parts`, the `PartsStore`), whose pieces are left out: their lanes rest there."""
    options = recipe_options(data)
    if options.mix not in FORMS:
        raise ValueError("not a walk that mixes parts")
    lanes: dict[str, list[PartPiece]] = {part: [] for part in PARTS}
    missing: dict[str, None] = {}
    find = finder(tracks)
    for d in data.get("pieces", []):
        tid = find(d)
        if tid not in emb or not parts.exists(tid):
            missing[d.get("label", d.get("path", ""))] = None
            continue
        marks = tuple(float(v) for v in d["marks"])
        apart = float("nan") if d.get("agreement") is None else 1 - float(d["agreement"])
        lanes[d["lane"]].append(PartPiece(
            float(d["at"]), float(d["length"]), tid, marks[0], float(d["gain_db"]), apart, apart,
            source_length=marks[-1] - marks[0], fade=tuple(float(v) for v in d["fade"]), lane=d["lane"],
            row=emb.segment_at(tid, marks[0] + 1e-6), beats=len(marks) - 1, up=int(d["up"]), bend=float(d["bend"]),
            marks=marks))
    start = next((p.track_id for p in lanes["rest"]), int(data.get("track_id", -1)))
    plan = {part: ShadowPlan(start, options, sorted(pieces, key=lambda p: p.at), FADES[part]) for part, pieces in lanes.items()}
    return PartsPlan(plan, float(data["beat"]), dict.fromkeys(PARTS, float(data.get("length", 0.0)))), list(missing)
