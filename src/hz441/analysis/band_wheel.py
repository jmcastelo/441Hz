"""The band wheel (M51): a song's rhythm wheel with a ring for each part, where one sees how the band plays together.

The song is folded as its rhythm wheel is (`analysis.rhythm_wheel`): once round is a group of L beats, whose first beat is at
twelve o'clock. A **place** is a twelfth of a beat, so that sixteenths and triplets both fall on places, and the first one is
centred on the beat. At every place each part has a **strength**. If Dettato has heard its notes (M56) it is 1 where one of them
starts and 0 elsewhere (`starts_of`): so the average says in how many of the bars. Else, and for the drums, which have no pitch, it
is how much the part rises there where its notes start (`part_notes`), or where the drums hit, beside its own strong ones,

    v = clip(s / max(q, FLOOR), 0, 1),

with s in dB and q the `STRONG`th percentile, over the beats in which the part plays, of the strongest place of each. The floor
keeps a part that never starts a clear note, a drone or a pad, from being all bright. On 100 pop songs whose notes are known the
average bar is that of the written notes with a correlation of 0.87 from Dettato's, and of 0.74 from the rises (New ideas §13.21).

- The **rings** are the parts in the order of the river (`river.ORDER`), the drums inside, in three: kick, snare and cymbals. A
  part that plays in less than `LEAST` of the beats has none, nor has what is left of the rest, which nobody knows.
- The **average bar** of a ring is the mean strength over the bars in which the part plays at that beat, and only the beats on
  the pulse, as in the groove signature. It is drawn as bright as it stands out of the ring's quiet places, beside its
  strongest (`Ring.glow`). So what starts all the time and nowhere more, such as the crackle of an old record that was taken for
  the drums, stays dark.
- **Every bar**: the bars themselves, from the start of the song to its end, as many together as there is room for
  (`Ring.glow_by_bars`).

So the places compare from song to song, and the brightness does not. No Qt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..features.beats import LEAD
from ..features.hits import PLACES, place_edges
from ..notes.rules import that_count
from ..parts.pair import LEFT
from .parts import PLAYS, label
from .rhythm_wheel import Wheel
from .river import ORDER

LEAST = 0.08                    # of the beats: a part that plays in fewer has no ring
STRONG, FLOOR = 75.0, 2.0       # the percentile of a part's strong starts, and the least that counts as one, in dB
DRUMS = ("Kick", "Snare", "Cymbals")
STRUCK = ("drums", "percussion")        # those of whom a network that looks for pitch hears next to nothing
LATER = 0.015                   # s: Dettato's notes start so long before the hit that a beat is set by, but not a singer's
THIN = 0.62                     # the width of a ring of the drums, beside another's
RING_IN, RING_OUT = 0.16, 0.95  # the rings' radii, as shares of the wheel's radius
QUIET = 20.0                    # percentile of a ring's average bar: its quiet places, which are dark
CLEAR = 0.2                     # what stands out of them by less than this is not fully bright, though it be the strongest
TOP = 98.5                      # percentile: the brightest of every bar
CURVE = 1.3                     # above 1: the weak ones darker
STARTS = 0.35                   # the strength from which a note is said to start


@dataclass
class Ring:
    name: str                   # "Kick", "Bass", …
    part: str                   # the part or instrument, which has the colour
    bars: np.ndarray            # (bars, L · PLACES) the strengths; NaN where the part does not play
    counted: np.ndarray         # (bars, L · PLACES) bool: what the average is taken over
    share: float                # of the song's beats in which the part plays
    finer: bool                 # whether it is of the notes that Dettato heard
    inner: float                # its radii, as shares of the wheel's
    outer: float

    @cached_property
    def average(self) -> np.ndarray:
        """(L · PLACES,) the average bar."""
        return _mean(np.where(self.counted, self.bars, np.nan))[0]

    @cached_property
    def often(self) -> np.ndarray:
        """(L · PLACES,) the share of the bars in which a note starts at each place or one beside it: played a little early or late,
        the same note falls there."""
        start = np.pad(self.bars.ravel() >= STARTS, 1)
        near = (start[:-2] | start[1:-1] | start[2:]).reshape(self.bars.shape)
        return _mean(np.where(self.counted & np.isfinite(self.bars), near, np.nan))[0]

    def _bright(self, strength: np.ndarray, strongest: float) -> np.ndarray:
        """How bright strengths are, 0–1, up to the `strongest`."""
        quiet = float(np.percentile(self.average, QUIET))
        return np.clip((strength - quiet) / max(strongest - quiet, CLEAR), 0, 1) ** CURVE

    @cached_property
    def glow(self) -> np.ndarray:
        """(L · PLACES,) how bright each place of the average bar is."""
        return self._bright(self.average, float(self.average.max()))

    def bins(self, room: int) -> np.ndarray:
        """Which of at most `room` bins each bar is in, the first bars in the first one."""
        n = len(self.bars)
        return np.arange(n) * max(1, min(int(room), n)) // max(n, 1)

    def glow_by_bars(self, room: int) -> np.ndarray:
        """(bins, L · PLACES) how bright each place is in the bars of each bin; NaN where the part does not play."""
        which = self.bins(room)
        mean, times = (np.array(x) for x in zip(*(_mean(self.bars[which == i]) for i in range(which[-1] + 1))))
        played = mean[times > 0]
        return np.where(times > 0, self._bright(mean, float(np.percentile(played, TOP)) if played.size else 1.0), np.nan)

    def first_bar(self, k: int, among: np.ndarray | None = None) -> int | None:
        """The first bar (or of those `among`) in which a note starts at place k, or else in which the part plays there."""
        strength = np.nan_to_num(self.bars[:, k], nan=-1.0)
        if among is not None:
            strength = np.where(among, strength, -1.0)
        for enough in (strength >= STARTS, strength >= 0):
            if enough.any():
                return int(np.argmax(enough))
        return None


def _mean(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the mean of each column over the rows where it is not NaN, 0 without any; how many those are)."""
    there = np.isfinite(rows)
    times = there.sum(axis=0)
    return np.where(there, rows, 0).sum(axis=0) / np.maximum(times, 1), times


@dataclass
class BandWheel:
    wheel: Wheel                # the song's beats: their bar (`ring`) and place in it
    rings: list[Ring]           # from the centre out

    @property
    def track_id(self) -> int:
        return self.wheel.track_id

    @property
    def finer(self) -> bool:
        """Whether rings are of the notes that Dettato heard."""
        return any(ring.finer for ring in self.rings)

    @property
    def places(self) -> int:
        """Once round."""
        return self.wheel.group * PLACES

    def edges(self, k: int) -> tuple[float, float]:
        """The angles between which place k lies, radians clockwise from twelve o'clock."""
        return 2 * np.pi * (k - 0.5) / self.places, 2 * np.pi * (k + 0.5) / self.places

    def place_at(self, angle: float) -> int:
        return int(np.floor(angle / (2 * np.pi) * self.places + 0.5)) % self.places

    def ring_at(self, radius: float) -> Ring | None:
        return next((ring for ring in self.rings if ring.inner <= radius < ring.outer), None)

    def cell(self, seconds: float) -> tuple[int, int]:
        """(bar, place) of a moment: a place begins half of it before its tick."""
        w = self.wheel
        b = w.beat_of(seconds)
        into = np.clip((seconds - w.times[b]) / max(float(w.durations[b]), 1e-6), 0, 1)
        k = int(np.floor(into * PLACES + 0.5))
        if k == PLACES:
            b, k = (b + 1, 0) if b + 1 < len(w.times) else (b, PLACES - 1)
        return int(w.ring[b]), int(w.place[b]) * PLACES + k

    def beat(self, bar: int, k: int) -> int | None:
        """The beat of the song that place k of a bar is in; None where the bar lacks it."""
        w = self.wheel
        found = np.flatnonzero((w.ring == bar) & (w.place == k // PLACES))
        return int(found[0]) if len(found) else None

    def turn(self, bar: int, k: int) -> tuple[float, float] | None:
        """(start, duration) in seconds of once round from place k of a bar; to the end of the song at most."""
        w, b = self.wheel, self.beat(bar, k)
        if b is None:
            return None
        into = k % PLACES / PLACES
        start = float(w.times[b] + into * w.durations[b])
        e = int(np.searchsorted(w.count, w.count[b] + w.group))         # (a bar cut short: from the next one's first beat)
        if e == len(w.times):
            return start, float(w.times[-1] + w.durations[-1]) - start
        end = float(w.times[e] + (into * w.durations[e] if w.count[e] == w.count[b] + w.group else 0))
        return start, end - start


def ring_names(names) -> list[str]:
    """Those of a song's parts and instruments that may have a ring, from the centre out."""
    return [name for name in ORDER if name in names and name != LEFT and not (name == "rest" and LEFT in names)]


def starts_of(part: str, notes: np.ndarray, times: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(beats, PLACES) 1 at the places in which one of the `notes` starts that Dettato heard in a `part`, 0 elsewhere."""
    edges = place_edges(times, durations)
    at = that_count(part, notes)[:, 0] - LEAD + (0 if part == "voice" else LATER)       # (a beat starts so long before its hit)
    place = np.searchsorted(edges, at, side="right") - 1
    found = np.zeros(len(edges) - 1)
    found[place[(place >= 0) & (place < len(found))]] = 1
    return found.reshape(-1, PLACES)


def band_wheel(wheel: Wheel, levels: Mapping[str, np.ndarray], starts: Mapping[str, np.ndarray], hits: np.ndarray,
               heard: Mapping[str, np.ndarray] | None = None) -> BandWheel:
    """`levels`: {part: (beats,) dB beside the song} (`parts.song_levels`); `hits`: (beats, 3, PLACES) of the drums; of all others
    `heard`: {part: (beats, PLACES) 1 or 0}, whether one of the finer notes starts there (`starts_of`), or else
    `starts`: {part: (beats, PLACES) dB} (`part_notes.part_starts`)."""
    heard = heard or {}
    shape = wheel.rings, wheel.group, PLACES
    counted = np.zeros(shape, bool)
    counted[wheel.ring, wheel.place] = (wheel.bars.sure > 0)[:, None]
    if not counted.any():
        counted[:] = True
    found = []
    for part in ring_names(levels):
        on = levels[part] > PLAYS
        if not len(on) or on.mean() < LEAST:
            continue
        of = heard if part in heard else starts
        for name, strength in zip(DRUMS, np.swapaxes(hits, 0, 1)) if part == "drums" else [(label(part), of[part])]:
            if part not in heard:
                strength = np.clip(strength / max(float(np.percentile(strength[on].max(axis=1), STRONG)), FLOOR), 0, 1)
            bars = np.full(shape, np.nan)
            bars[wheel.ring, wheel.place] = np.where(on[:, None], strength, np.nan)
            found.append((name, part, bars, float(on.mean())))
    width = np.array([THIN if part == "drums" else 1.0 for _, part, _, _ in found])
    at = RING_IN + (RING_OUT - RING_IN) * np.concatenate([[0], np.cumsum(width)]) / max(width.sum(), 1e-9)
    flat = wheel.rings, wheel.group * PLACES
    return BandWheel(wheel, [Ring(name, part, bars.reshape(flat), counted.reshape(flat), share, part in heard, *map(float, at[i:i + 2]))
                             for i, (name, part, bars, share) in enumerate(found)])
