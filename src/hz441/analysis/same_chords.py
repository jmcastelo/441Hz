"""Find the passages of the library that go through the same chords, in any key (M44).

A passage is `LENGTH` beats. Two of them agree at a beat when both have the same chord there; as each song's chords are
known by their chances p (`analysis.harmony`), the chance of that, the first being moved up by r semitones, is

    a_r(b, b') = Σ_c p_b(c − r) · p_b'(c) .

The **agreement** of two passages is its mean over their beats, in order, for the best r. An unsure chord spreads its
chances and counts less. In the mean every chord weighs the same, however long it lasts, or a long one would be matched by
anything that stays on it; the weights are those of one passage and those of the other, and the lower mean counts.

The chances compared are those of each passage by itself (`Chords.alone`): with the help of the song's other rounds a chord is
more often right, but passages of a song become alike, and the first one found is no better (New ideas §13.12).

How it was tried, and against what: New ideas §13.9, and M46 for the chords that networks hear. No Qt.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from ..chords.store import NETWORKS, ChordStore
from ..features.part_notes import part_notes
from ..features.store import FeatureStore
from ..parts.store import PartsStore
from .harmony import N_CHORDS, NONE, Chords, best_chords, chord_name
from .neighbors import spread

LENGTH = 16             # beats
GOOD = 0.6              # an agreement from which a match is worth hearing: a third of the sung passages have one
BRIEF = 2               # a chord shorter than this, often a slip, weighs as if it lasted this long


@dataclass
class ChordMatch:
    track_id: int
    time: float             # start of the matching passage (s)
    agreement: float        # 0–1
    up: int                 # how many semitones higher than the source it is, −5 to 6
    chords: str             # its chords, as they are in the source's key


@dataclass
class Found:
    """What a search found, and what it was looking for."""
    time: float                     # start of the source passage (s)
    chords: str                     # its chords; "" if it has none
    matches: list[ChordMatch]       # none if it has fewer than two different chords
    songs: int                      # how many others have a passage with an agreement of `GOOD`: many for a common turn


def moved(chord: np.ndarray, up: int) -> np.ndarray:
    """Chord numbers `up` semitones higher; none stays none."""
    chord = np.asarray(chord)
    return np.where(chord == NONE, NONE, (chord % 12 + up) % 12 + chord // 12 * 12)


def sequence(chord: np.ndarray) -> list[int]:
    """The chords of a passage one after the other, each once while it lasts; without the beats that have none."""
    chord = np.asarray(chord)
    chord = chord[chord != NONE]
    return chord[np.r_[True, np.diff(chord) != 0]].tolist() if len(chord) else []


def names(chord: np.ndarray) -> str:
    return " ".join(chord_name(c, short=True) for c in sequence(chord))


@njit(cache=True)
def _weights(chord: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    """(starts, length): the weight of each beat of the passages, one over how long its chord lasts there; they add up to 1."""
    out = np.empty((len(starts), length), np.float32)
    for i, a in enumerate(starts):
        first = 0
        for b in range(1, length + 1):
            if b == length or chord[a + b] != chord[a + first]:
                out[i, first:b] = 1 / max(b - first, BRIEF)
                first = b
        out[i] /= out[i].sum()
    return out


@njit(cache=True)
def _agreement(same: np.ndarray, starts: np.ndarray, own: np.ndarray, weights: np.ndarray, best: np.ndarray, turn: np.ndarray,
               up: int) -> None:
    """From the chance `same` (beats, length) that each beat has the chord of each of the source's: the agreement of every
    passage, written to `best`, with `up` to `turn`, where it is higher than what was there."""
    for i in range(len(starts)):
        a, by_source, by_match = starts[i], np.float32(0), np.float32(0)
        for b in range(len(own)):
            by_source += own[b] * same[a + b, b]
            by_match += weights[i, b] * same[a + b, b]
        value = min(by_source, by_match)
        if value > best[i]:
            best[i], turn[i] = value, up


class ChordIndex:
    """The chords of a set of songs, {track_id: (start of its beats, Chords)}, searched passage against passage."""

    def __init__(self, songs: dict[int, tuple[np.ndarray, Chords]], length: int = LENGTH):
        songs = {t: s for t, s in songs.items() if len(s[0]) >= length}
        self.length = length
        self.track_ids = np.array(list(songs), np.int64)
        sizes = [len(times) for times, _ in songs.values()]
        self.offsets = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)])
        self.times = np.concatenate([times for times, _ in songs.values()] or [np.zeros(0)])
        self.chord = np.concatenate([c.chord for _, c in songs.values()] or [np.zeros(0, np.int64)])
        chances = [np.asarray(c.chances if c.alone is None else c.alone, np.float32) for _, c in songs.values()]
        chances = chances or [np.zeros((0, N_CHORDS), np.float32)]
        self.chances = np.concatenate(chances)
        # The passages that fit into their song: where each starts, and the place of its song.
        self.starts = np.concatenate([np.arange(a, a + n - length + 1) for a, n in zip(self.offsets, sizes)]
                                     or [np.zeros(0, np.int64)])
        self.owner = np.repeat(np.arange(len(sizes)), [n - length + 1 for n in sizes])
        self.weights = _weights(self.chord, self.starts, length)

    def __contains__(self, track_id: int) -> bool:
        return bool((self.track_ids == track_id).any())

    def passage(self, track_id: int, time: float) -> int:
        """The first beat (a row of `chances`) of the passage that starts at `time`, or of the song's last whole one."""
        i = int(np.flatnonzero(self.track_ids == track_id)[0])
        a, b = self.offsets[i], self.offsets[i + 1]
        return int(np.clip(a + np.searchsorted(self.times[a:b], time, side="right") - 1, a, b - self.length))

    def agreements(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """(passages,) each: the agreement of the passage at `row` with every other, moved up by the 0–11 semitones that
        make it highest; and these."""
        source = self.chances[row:row + self.length]
        own = _weights(self.chord, np.array([row]), self.length)[0]
        best, turn = np.full(len(self.starts), -1, np.float32), np.zeros(len(self.starts), np.int64)
        for up in range(12):
            turned = np.concatenate([np.roll(source[:, :12], up, 1), np.roll(source[:, 12:24], up, 1), source[:, 24:]], 1)
            _agreement(self.chances @ turned.T, self.starts, own, self.weights, best, turn, up)
        return best, turn

    def query(self, track_id: int, time: float, k: int = 10, other_tracks_only: bool = True, min_gap: float = 8.0,
              max_per_track: int | None = 2) -> Found:
        """The passages that agree most with the one at `time` in `track_id`, spread as `PassageIndex.query` does. With a
        single chord nothing changes, and there is nothing to look for."""
        row = self.passage(track_id, time)
        start, chord = float(self.times[row]), self.chord[row:row + self.length]
        if len(set(sequence(chord))) < 2:
            return Found(start, names(chord), [], 0)
        best, turn = self.agreements(row)
        good = self.track_ids[np.unique(self.owner[best >= GOOD])]
        n = max(k * 50, 500)
        while True:                                         # widen until k distinct matches are found
            n = min(n, len(best))
            order = np.argpartition(-best, n - 1)[:n]
            order = order[np.argsort(-best[order], kind="stable")]
            kept = order[spread(self.track_ids[self.owner[order]], self.times[self.starts[order]], track_id, start, k,
                                other_tracks_only, min_gap, max_per_track)]
            if len(kept) >= k or n == len(best):
                break
            n *= 4
        matches = []
        for i in kept:
            a, up = int(self.starts[i]), int(turn[i])
            matches.append(ChordMatch(int(self.track_ids[self.owner[i]]), float(self.times[a]), float(best[i]),
                                      up if up <= 6 else up - 12, names(moved(self.chord[a:a + self.length], -up))))
        return Found(start, names(chord), matches, int((good != track_id).sum()))


class ChordBook:
    """The chords of the songs that networks have heard or that are separated, each from the best there is of it
    (`harmony.best_chords`): read once, and again only when that changes."""

    def __init__(self, parts: PartsStore, store: FeatureStore, heard: ChordStore):
        self.parts, self.store, self.heard = parts, store, heard
        self._songs: dict[int, tuple[tuple, np.ndarray, Chords]] = {}   # with when what they are read from was written
        self.tuning: dict[int, float] = {}                  # of the songs read: semitones away from A = 440 Hz

    def _song(self, track_id: int) -> tuple[tuple, np.ndarray, Chords] | None:
        written = (self.store.newest([track_id]), self.parts.notes_written(track_id, self.store.cfg.key),
                   *(self.heard.written(track_id, network) for network in NETWORKS))
        if not any(written[1:]):
            return None
        known = self._songs.get(track_id)
        if known is not None and known[0] == written:
            return known
        song = self.store.load(track_id, groups=())
        times = np.asarray(song.times, np.float64)
        self.tuning[track_id] = float(song.frame_song.get("tuning") or 0.0)

        def notes():
            found = part_notes(self.parts, track_id, self.store.cfg, len(times))
            return None if found is None else {part: v["notes"] for part, v in found.items()}

        found, _source = best_chords(track_id, self.heard, times, song.durations, notes)
        if found is None:
            return None
        small = {k: v.astype(np.float32) for k, v in (("chances", found.chances), ("alone", found.alone)) if v is not None}
        return written, times, replace(found, **small)

    def songs(self, track_ids: Iterable[int]) -> dict[int, tuple[np.ndarray, Chords]]:
        """{track_id: (start of its beats, Chords)} of those of these songs whose chords are known."""
        ids = [int(t) for t in track_ids]
        with ThreadPoolExecutor(4) as pool:                 # (most of it is unpacking files, which runs side by side)
            found = dict(zip(ids, pool.map(self._song, ids)))
        self._songs.update({t: s for t, s in found.items() if s is not None})
        return {t: s[1:] for t, s in found.items() if s is not None}

    def index(self, track_ids: Iterable[int]) -> ChordIndex:
        return ChordIndex(self.songs(track_ids))
