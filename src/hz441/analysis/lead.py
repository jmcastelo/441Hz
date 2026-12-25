"""Who carries the tune of a song whose instruments were separated (M48): its singer or one of its instruments, beat by beat.

The candidates i are the voice and the instruments (`parts.pair`), each with its own line (`analysis.tune`), read as a singer's is;
but those that play several notes at a time (`CHORDS`) as the tune of a whole mix is, which looks higher up. At a beat b each is
weighed by `CLUES` x_i(b), read over the `WINDOW` beats around: how loud it is, beside the song and beside the loudest other;
how much of the time it plays; how high its line lies, and how far over the highest other one; how much of what it plays is in
one note at a time; and which kind of instrument it is (`KINDS`), as a piano mostly accompanies and a trumpet hardly ever does.
With s_i(b) = w · x_i(b),

    p_i(b) = exp s_i(b) / Σ_j exp s_j(b)

is the chance that it leads, and the leaders are the path i(b) that maximises

    Σ_b ln p_i(b)(b) − `CHANGE` · (the number of times the leader changes)

so that the tune does not go to the piano while a singer breathes. The `WEIGHTS` are a conditional logistic regression, fitted
once to the solos that people have marked in 67 jazz recordings (New ideas §13.13), but for the voice's, raised by one: few sing
in those, and a loud guitar would take the tune from a soft singer. Where the leader rests there is no tune.

`tune_pitches`: the median pitch of those tunes, for the song statistics. No Qt.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..config import FeatureConfig
from ..features.part_notes import part_notes
from ..parts import PARTS
from ..parts.pair import LEFT
from ..parts.store import PartsStore
from ..progress import Progress, report
from .parts import PLAYS, over_beats
from .tune import LEAP_BEAT, MIX, VOICE, Reader, tune, tune_pitch

WINDOW = 17                 # beats
CHANGE = 16.0
LEADS = 0.2                 # a part, or those who lead, that plays in less of the song than this does not carry its line
KINDS = {"voice": ("voice",), "winds": ("trumpet", "low brass", "saxophone", "woodwinds"), "bowed strings": ("violins", "cellos"),
         "guitars": ("electric guitar", "acoustic guitar", "plucked strings"), "keyboards": ("piano", "organ", "synthesiser"),
         "percussion": ("percussion",)}
CHORDS = KINDS["guitars"] + KINDS["keyboards"]
CLUES = ("level", "level beside the loudest other", "how much of the time it plays", "height", "height over the highest other",
         "one note at a time", *KINDS)
WEIGHTS = np.array([0.44, 0.71, 0.15, 0.26, 0.48, 0.12, 1.60, 0.61, -0.04, -0.33, -0.88, 0.04])
_NO_HEIGHT = 60.0           # MIDI: of a part that hardly plays
_LOWEST = 45.0              # and the highest other line, when no other plays


@dataclass(frozen=True, eq=False)
class Lead:
    names: tuple[str, ...]  # the voice, first, and the song's instruments
    who: np.ndarray         # (beats,) which of them leads
    lines: np.ndarray       # (names, beats) the line of each, as MIDI numbers; NaN where it does not play

    @property
    def tune(self) -> np.ndarray:
        """(beats,) the line of who leads."""
        return self.lines[self.who, np.arange(len(self.who))]

    def line(self, instruments: bool) -> np.ndarray:
        """(beats,) the line of the instruments that lead, NaN where the voice does; or of the voice, wherever it sounds."""
        return np.where(self.who > 0, self.tune, np.nan) if instruments else self.lines[0]

    def leading(self, start: float, end: float, times: np.ndarray) -> list[str]:
        """Those that lead in some beat from `start` to `end`, in seconds, of the beats at `times`."""
        first = max(0, int(np.searchsorted(times, start, side="right")) - 1)
        return [self.names[i] for i in np.unique(self.who[first:max(first + 1, int(np.searchsorted(times, end)))])]


def reader(name: str) -> Reader:
    """What the line of the voice or of an instrument is followed by."""
    return MIX if name in CHORDS else VOICE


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


def who_leads(store: PartsStore, track_id: int, cfg: FeatureConfig, times: np.ndarray, durations: np.ndarray) -> Lead | None:
    """Who leads at each beat of a song; None if its instruments, or their notes, are not there, or those who lead hardly play."""
    if not store.exists(track_id):
        return None
    names = ("voice", *(name for name in store.instruments(track_id) if name != LEFT))
    found = part_notes(store, track_id, cfg, len(times), names) if len(names) > 1 else None
    if found is None:
        return None
    parts, own = store.levels(track_id), store.instrument_levels(track_id)
    levels = over_beats(np.concatenate([parts[[PARTS.index("voice")]], own[:len(names) - 1], parts[-1:]]), times, durations)
    lines = np.stack([tune(v["notes"], v["pitch"], leap=LEAP_BEAT, reader=reader(name)) for name, v in found.items()])
    lines = np.where(levels > PLAYS, lines, np.nan)
    lead = Lead(names, leaders(clues(names, levels, lines, np.stack([v["notes"] for v in found.values()]))), lines)
    return lead if np.isfinite(lead.tune).mean() >= LEADS else None


def tune_pitches(store: PartsStore, cfg: FeatureConfig, emb, track_ids: Iterable[int],
                 progress: Progress | None = None) -> dict[int, float]:
    """The median pitch of the tune of these songs of a space, for those where somebody is known to lead (some 25 ms each)."""
    todo = sorted(store.with_instruments().intersection(int(t) for t in track_ids))
    out = {}
    for i, tid in enumerate(todo):
        report(progress, "Tunes", i, len(todo))
        rows = emb.rows(tid)
        try:
            lead = who_leads(store, tid, cfg, emb.times[rows], emb.durations[rows])
        except (OSError, ValueError):           # removed meanwhile, or damaged
            continue
        if lead is not None and np.isfinite(pitch := tune_pitch(lead.tune)):
            out[tid] = pitch
    return out
