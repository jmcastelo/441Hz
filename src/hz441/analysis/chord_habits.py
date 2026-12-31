"""What the songs of a walk do with chords (M57), for who writes some without having learnt how: which one mostly comes after another, and where
some that are written can be heard.

**Habits** (`habits`). Every change from one chord to the next is told in C major or A minor, from the key in which most of the chords around it lie.
Both chords last half a bar or more: what is shorter is as often a slip of the network that heard it as a chord. After F so comes C, or G, whatever
the songs' keys. How often tells each time, so a song that goes round for long says more than one that does it once.

**Examples** (`examples`). A name such as Dm says little, its sound everything. Of each song that place is taken where the chords fit best, in whatever
key it is there. No Qt.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..parts_choice import turned
from ..written_chords import BAR, by_the_beat
from .harmony import NONE
from .song_rounds import key_around

if TYPE_CHECKING:
    from ..parts_walk import Material

SHORT = BAR // 2            # beats: a chord that lasts less is not counted, and does not part those beside it
CLEAR = 0.6                 # a place is an example if so much of it is on the chords; the walk calls 0.5 met
LONGEST = 8 * BAR           # beats: more of a round is not played
MOST = 12                   # songs


class Next(NamedTuple):
    chord: int              # as if in C major or A minor (`harmony`)
    share: float            # of the changes from the chord before
    songs: int              # in which it comes after that


class Example(NamedTuple):
    track_id: int
    start: float            # s
    end: float
    key: int                # 0–11: in which the chords sound there
    fit: float              # how much of the place is on them, 0–1


def habits(m: Material, pool: np.ndarray) -> dict[int, list[Next]]:
    """{a chord: what comes after it, the most frequent first}, in the songs of the pool (songs,)."""
    cut = np.flatnonzero(np.diff(m.chord, prepend=-1) | np.diff(m.song, prepend=-1))
    ends = np.append(cut[1:], len(m.chord))
    good = (m.chord[cut] != NONE) & (ends - cut >= SHORT) & pool[m.song[cut]]
    cut, ends = cut[good], ends[good]
    a, b = cut[:-1], cut[1:]
    follow = (m.song[a] == m.song[b]) & (b - ends[:-1] < SHORT) & (m.chord[a] != m.chord[b])
    a, b = a[follow], b[follow]
    key = key_around(m, b)
    pairs = Counter(zip(_home(m.chord[a], key).tolist(), _home(m.chord[b], key).tolist()))
    songs = Counter((x, y) for x, y, _ in set(zip(_home(m.chord[a], key).tolist(), _home(m.chord[b], key).tolist(), m.name[m.song[b]].tolist())))
    total, out = Counter(), {}
    for (x, _), n in pairs.items():
        total[x] += n
    for (x, y), n in sorted(pairs.items(), key=lambda one: (-one[1], one[0])):
        out.setdefault(x, []).append(Next(y, n / total[x], songs[x, y]))
    return out


def _home(chord: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Chords (none of them `NONE`) as they are called if each one's key is C."""
    return (chord % 12 - key) % 12 + chord // 12 * 12


def examples(m: Material, pool: Iterable[int] | None, text: str) -> list[Example]:
    """Where the songs of the pool (track ids; None: all) play what is written, once through, each at its best place; the clearest first."""
    from ..wished_chords import CERTAIN, on_them
    chords = by_the_beat(text)[:LONGEST]
    s = m.windows(len(chords))[0]
    s = s[m.songs(pool)[m.song[s]]]
    if not len(s):
        return []
    fit = np.stack([on_them(m.chances, s, turned(CERTAIN[chords], key)) for key in range(12)], axis=1)
    key, fit = fit.argmax(1), fit.max(1)
    order = np.argsort(-fit, kind="stable")
    _, first = np.unique(m.name[m.song[s[order]]], return_index=True)
    best = [k for k in order[np.sort(first)] if fit[k] >= CLEAR][:MOST]
    return [Example(int(m.track_ids[m.song[s[k]]]), float(m.times[s[k]]), float(m.ends[s[k] + len(chords) - 1]), int(key[k]), float(fit[k])) for k in best]

