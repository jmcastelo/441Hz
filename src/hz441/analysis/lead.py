"""Who carries the tune of a song whose instruments were separated (M48): its singer or one of its instruments, beat by beat.

The candidates i are the voice and the instruments (`parts.pair`), if any was found, each with its own line (`analysis.tune`), read as a singer's is;
but those that play several notes at a time (`tune.CHORDS`) as the tune of a whole mix is, which looks higher up. At a beat b each is
weighed by `CLUES` x_i(b), read over the `WINDOW` beats around: how loud it is, beside the song and beside the loudest other;
how much of the time it plays; how high its line lies, and how far over the highest other one; how much of what it plays is in
one note at a time; and which kind of instrument it is (`parts.KINDS`), as a piano mostly accompanies and a trumpet hardly ever does.
With s_i(b) = w · x_i(b),

    p_i(b) = exp s_i(b) / Σ_j exp s_j(b)

is the chance that it leads, and the leaders are the path i(b) that maximises

    Σ_b ln p_i(b)(b) − `CHANGE` · (the number of times the leader changes)

so that the tune does not go to the piano while a singer breathes. The `WEIGHTS` are a conditional logistic regression, fitted
once to the solos that people have marked in 67 jazz recordings (New ideas §13.13), but for the voice's, raised by one: few sing
in those, and a loud guitar would take the tune from a soft singer. Where the leader rests there is no tune.

**With the finer notes** (M56), those of Dettato, the tune of an instrument that leads is their top line (`analysis.top_line`), if
Dettato was asked and they are wanted. The voice keeps the line of `analysis.tune`, which follows a singer better, and who leads is
found as ever, from the program's own lines.

The bass and the drums are no candidates, as they play nearly all the time and lead hardly ever. When they do, in a **solo**, the
others are silent or nearly so, which the levels tell (`solos`; New ideas §13.17). They come last among a `Lead`'s names. The bass is
then followed as the tune; the drums have none. No Qt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..config import FeatureConfig
from ..features.part_notes import NOBODY, part_notes
from ..notes.rules import that_count
from ..parts import PARTS
from ..parts.pair import LEFT
from ..parts.store import PartsStore
from .parts import KINDS, PLAYS, song_levels
from .top_line import by_beats, highest
from .tune import LEAP_BEAT, reader, tune

WINDOW = 17                 # beats
CHANGE = 16.0
LEADS = 0.2                 # a part, or those who lead, that plays in less of the song than this does not carry its line
CLUES = ("level", "level beside the loudest other", "how much of the time it plays", "height", "height over the highest other",
         "one note at a time", *KINDS)
WEIGHTS = np.array([0.44, 0.71, 0.15, 0.26, 0.48, 0.12, 1.60, 0.61, -0.04, -0.33, -0.88, 0.04])
SOLOISTS = ("bass", "drums")
BASS_OVER = 10.0            # dB: a bass solo is so much louder than all who could lead together …
BASS_NAMELESS = -3.0        # … and than what is left, where an instrument without a name may be, or some of the bass itself
DRUMS_OVER = 8.0            # dB: a drum solo, with the percussion, is so much louder than everybody else together
DRUMS_PERCUSSION = -10.0    # … and the drums than the percussion: below that it may be a vibraphone, which has a tune
SOLO_LEVEL = -20.0          # dB beside the song: a softer one is no solo
SOLO_WINDOW = 9             # beats over which those levels are averaged
SOLO_BEATS = 16             # the shortest solo …
SOLO_PAUSE = 8              # … and the pause that ends one
REST = 16                   # beats: who leads and rests so long does not lead there …
STRETCH = 4                 # … nor does who plays less than this between two such rests
_NO_HEIGHT = 60.0           # MIDI: of a part that hardly plays
_LOWEST = 45.0              # and the highest other line, when no other plays


@dataclass(frozen=True, eq=False)
class Lead:
    names: tuple[str, ...]  # the voice, first, the song's instruments, and the `SOLOISTS`
    who: np.ndarray         # (beats,) which of them leads
    lines: np.ndarray       # (names, beats) the line of each, as MIDI numbers; NaN where it does not play, and for the drums
    levels: np.ndarray      # (names, beats) how loud each is, dB beside the song
    tops: Mapping[str, np.ndarray] = field(default_factory=dict)        # {name: `top_line.highest`} of those whose line is of the finer notes

    @property
    def tune(self) -> np.ndarray:
        """(beats,) the line of who leads."""
        return self.lines[self.who, np.arange(len(self.who))]

    @property
    def sounding(self) -> np.ndarray:
        """(beats,) whether who leads plays."""
        return np.isfinite(self.tune) | (np.array(self.names)[self.who] == "drums")

    @property
    def finer(self) -> bool:
        """Whether the tune is of the finer notes somewhere."""
        return any((self.who == self.names.index(name)).any() for name in self.tops)

    def stretches(self) -> list[tuple[int, int, int]]:
        """(first beat, end beat, who) of each stretch that one of them leads, but for the rests of `REST` beats or more, in which
        nobody does, and for what is shorter than `STRETCH`."""
        who = self.who.copy()
        for a, b in _runs(~self.sounding):
            if b - a >= REST:
                who[a:b] = -1
        return _long_enough(who)

    def line(self, instruments: bool) -> np.ndarray:
        """(beats,) the line of the instruments that lead, NaN where the voice or one of the `SOLOISTS` does; or of the voice,
        wherever it sounds."""
        if not instruments:
            return self.lines[0]
        theirs = np.array([i > 0 and name not in SOLOISTS for i, name in enumerate(self.names)])
        return np.where(theirs[self.who], self.tune, np.nan)

    def leading(self, start: float, end: float, times: np.ndarray) -> list[str]:
        """Those that lead in some beat from `start` to `end`, in seconds, of the beats at `times`."""
        first = max(0, int(np.searchsorted(times, start, side="right")) - 1)
        return [self.names[i] for i in np.unique(self.who[first:max(first + 1, int(np.searchsorted(times, end)))])]


def turns(kept: np.ndarray) -> list[tuple[int, int, int]]:
    """(first beat, end beat, who) of each stretch that one of them leads, as `Lead.stretches`, from what is kept of a song beside
    its notes (`part_notes.part_leader`). A short pause goes to who led before it, and one at the beginning to nobody."""
    who = np.where(kept == NOBODY, -1, kept.astype(np.int64))
    for a, b in _runs(who < 0):
        if a and b - a < REST:
            who[a:b] = who[a - 1]
    return _long_enough(who)


def _long_enough(who: np.ndarray) -> list[tuple[int, int, int]]:
    """(first beat, end beat, who) of the stretches of `STRETCH` beats or more in which it is the same one: −1 is nobody."""
    cuts = np.flatnonzero(np.diff(who, prepend=-2, append=-2))
    return [(int(a), int(b), int(who[a])) for a, b in zip(cuts[:-1], cuts[1:]) if who[a] >= 0 and b - a >= STRETCH]


def _around(values: np.ndarray) -> np.ndarray:
    return uniform_filter1d(values.astype(np.float64), WINDOW, axis=-1, mode="nearest")


def _highest_other(values: np.ndarray, least: float) -> np.ndarray:
    """For each row, the greatest of the others at each place; `least` if there is none."""
    return np.stack([np.max(np.delete(values, i, axis=0), axis=0, initial=least) for i in range(len(values))])


def clues(names: tuple[str, ...], levels: np.ndarray, lines: np.ndarray, notes: np.ndarray) -> np.ndarray:
    """(beats, names, `CLUES`) from each part's level (dB beside the song), line (NaN where it does not play), both
    (names, beats), and notes (names, beats, 84)."""
    on = np.isfinite(lines)
    often = _around(on)
    some = np.maximum(often, 1e-3)
    level = 10 * np.log10(np.maximum(_around(10 ** (levels / 10)), 1e-6))
    height = np.where(often > 0.05, _around(np.where(on, lines, 0.0)) / some, _NO_HEIGHT)
    single = notes.max(axis=2) / np.maximum(notes.sum(axis=2), 1e-9)
    found = [np.clip(level, -40, 10) / 10,
             np.clip(level - _highest_other(level, -60.0), -30, 30) / 10,
             often,
             (height - 65) / 12,
             np.clip(height - _highest_other(np.where(often > 0.3, height, _LOWEST), _LOWEST), -24, 24) / 12,
             np.clip(_around(np.where(on, single, 0.0)) / some, 0, 1)]
    found += [np.repeat([[float(name in kind)] for name in names], levels.shape[1], axis=1) for kind in KINDS.values()]
    return np.stack(found, axis=-1).transpose(1, 0, 2)


def leaders(x: np.ndarray, weights: np.ndarray = WEIGHTS, change: float = CHANGE) -> np.ndarray:
    """(beats,) which candidate leads, from their `clues`: the best path."""
    s = x @ weights
    s -= s.max(axis=1, keepdims=True)
    s -= np.log(np.exp(s).sum(axis=1, keepdims=True))
    n, k = s.shape
    if not n:
        return np.zeros(0, np.int64)
    back, score = np.zeros((n, k), np.int64), s[0].copy()
    for b in range(1, n):
        best = int(score.argmax())
        stay = score >= score[best] - change
        back[b] = np.where(stay, np.arange(k), best)
        score = np.where(stay, score, score[best] - change) + s[b]
    out = np.empty(n, np.int64)
    out[-1] = score.argmax()
    for b in range(n - 1, 0, -1):
        out[b - 1] = back[b, out[b]]
    return out


def _runs(on: np.ndarray) -> np.ndarray:
    """(runs, 2) the first beat and the end of each stretch where `on` is true."""
    return np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))).reshape(-1, 2)


def _long(on: np.ndarray) -> np.ndarray:
    """`on` (beats,) with the short pauses in it filled, and then without the stretches too short for a solo."""
    on = on.copy()
    for a, b in _runs(~on):
        if 0 < a and b < len(on) and b - a < SOLO_PAUSE:
            on[a:b] = True
    for a, b in _runs(on):
        if b - a < SOLO_BEATS:
            on[a:b] = False
    return on


def solos(names: Sequence[str], levels: np.ndarray) -> dict[str, np.ndarray]:
    """Where the `SOLOISTS` lead, {name: (beats,)}, from the levels ((names, beats) dB beside the song) of a song's four parts, its
    instruments and what is left. Where both seem to, it is the drums."""
    power = {name: uniform_filter1d(10 ** (row / 10), SOLO_WINDOW, mode="nearest") for name, row in zip(names, levels.astype(np.float64))}
    none = np.zeros(levels.shape[1])
    bass, drums, percussion = power["bass"], power["drums"], power.get("percussion", none)
    others = np.maximum(power["rest"] - percussion, 0) + power["voice"]
    could = sum((v for name, v in power.items() if name not in (*PARTS, LEFT)), power["voice"])
    left = np.minimum(power.get(LEFT, none), others)

    def over(a: np.ndarray, b: np.ndarray, db: float) -> np.ndarray:
        return a > b * 10 ** (db / 10)

    loud = 10 ** (SOLO_LEVEL / 10)
    d = _long(over(drums + percussion, others + bass, DRUMS_OVER) & over(drums, percussion, DRUMS_PERCUSSION) & (drums + percussion > loud))
    b = _long(over(bass, could, BASS_OVER) & over(bass, left, BASS_NAMELESS) & (bass > loud))
    return {"bass": b & ~d, "drums": d}


def who_leads(store: PartsStore, track_id: int, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray, finer: bool = False
              ) -> Lead | None:
    """Who leads at each beat of a song; None if its instruments, or their notes, are not there, or those who lead hardly play. With
    the `finer` notes, if it has them, for whom they are better. (Who it is alone is kept beside the notes: `part_notes.part_leader`.)"""
    if not store.exists(track_id):
        return None
    instruments = store.instruments(track_id)
    names = ("voice", *(name for name in instruments if name != LEFT))
    found = part_notes(store, track_id, cfg, len(times), (*names, "bass")) if instruments else None
    lead = None if found is None else lead_of(names, found, *song_levels(store, track_id, times, durations))
    return lead if lead is None or not finer else with_tops(lead, {name: store.played(track_id, name) for name in names if name != "voice"},
                                                            np.asarray(times, np.float64), np.asarray(durations, np.float64))


def has_tops(store: PartsStore, track_id: int) -> bool:
    """Whether the finer notes of a song give one of those who can lead another line: it has instruments, which have been heard."""
    return store.has_played(track_id) and any(name != LEFT for name in store.instruments(track_id))


def with_tops(lead: Lead, played: Mapping[str, np.ndarray | None], times: np.ndarray, durations: np.ndarray) -> Lead:
    """The same leaders, with the top line of the notes that Dettato heard ({name: rows of start, end, pitch, how sure}; None if it
    was not asked) as the line of each of these, where it plays."""
    seconds = float(times[-1] + durations[-1]) if len(times) else 0.0
    tops = {name: highest(that_count(name, notes), seconds) for name, notes in played.items() if notes is not None}
    lines = lead.lines.copy()
    for name, top in tops.items():
        i = lead.names.index(name)
        lines[i] = np.where(lead.levels[i] > PLAYS, by_beats(top, times, durations), np.nan)
    return replace(lead, lines=lines, tops=tops)


def lead_of(names: tuple[str, ...], found: Mapping[str, Mapping[str, np.ndarray]], everybody: Sequence[str], levels: np.ndarray
            ) -> Lead | None:
    """Who leads, from the notes that were `found` of those who can, their `names`, and of the bass, last ({name: {"notes", "pitch"}}),
    and how loud `everybody` is (`parts.song_levels`)."""
    mine = levels[[everybody.index(name) for name in found]]
    lines = np.stack([tune(v["notes"], v["pitch"], leap=LEAP_BEAT, reader=reader(name)) for name, v in found.items()])
    lines = np.where(mine > PLAYS, lines, np.nan)
    who = leaders(clues(names, mine[:-1], lines[:-1], np.stack([found[name]["notes"] for name in names])))
    names += SOLOISTS
    for name, at in solos(everybody, levels).items():
        who[at] = names.index(name)
    lead = Lead(names, who, np.concatenate([lines, np.full((1, len(who)), np.nan)]),
                np.concatenate([mine, levels[[everybody.index("drums")]]]))
    return lead if lead.sounding.mean() >= LEADS else None
