"""A song's tapestry: one cell a beat, woven in rows, coloured by any measure of the beat.

Two **layouts** place the beats. *By parts* folds the song on the rhythm wheel's group of `L` beats
and its count of beats c, whose remainder by `L` is a beat's place in the bar: a row holds `W` groups, every
part of the form starts a new row, and beat b of a part that starts at beat a lies in column
(c_a mod L) + (c_b − c_a) of the part's rows, wrapping every `W L` columns, so the beats keep their place in
the bar (a bar cut short leaves empty cells) and the parts their own rows (they seldom last a whole number of
groups). *Sequential* lays the beats out in
reading order, `w` to a row: beat b in row ⌊b / w⌋, column b mod w. Wrapping a sequence at a chosen
width is a way of finding a period by eye: at a repeat's length like stacks on like in vertical
stripes, and one beat off the stripes lean.

Each cell is coloured by a **measure** of its beat: a category (the sound state, in the states'
palette, `state_colors`; the part's letter; the key's place with its clarity) or a value (the scalar measures every space
stores, the key's clarity, and the speed: the distance from the previous beat in the space), scaled to
0–1 by the 5th and 95th percentiles of the song's audible beats (to find patterns within it) or of the
space's (so that songs compare).
No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..embedding.measures import MEASURES, SCALARS
from . import keys as K

LOW_Q, HIGH_Q = 5.0, 95.0
MAX_WIDTH = 128                 # the longest row in sequence
BAR_CHOICES = (1, 2, 4)         # groups a row by parts, besides Auto (0)
LENGTH_GROUPS = (1, 2, 4, 8)    # suggested row lengths: the group times these
RECUR_AGREE = 0.75              # a row recurs when another agrees in this share of its cells

CATEGORIES = {"state": "State", "part": "Part", "key": "Key"}
EXTRA_VALUES = {"clarity": "Key clarity", "speed": "Speed"}


def value_measures() -> dict[str, str]:
    """The value measures, key → label: the space's scalars, the key's clarity, the speed."""
    out = {name: MEASURES[name].label for name in SCALARS}
    out.update(EXTRA_VALUES)
    return out


def is_category(key: str) -> bool:
    return key in CATEGORIES


@dataclass
class Layout:
    """Where each beat's cell lies: row and column per beat; `margins` the (row, letter) of each part's
    first row (by parts only)."""
    row: np.ndarray             # (n,) int
    col: np.ndarray             # (n,) int
    rows: int
    width: int                  # columns
    group: int                  # L (the thin lines between groups); 0: none (sequential)
    by_parts: bool
    margins: list[tuple[int, int]]

    def beat_at(self, row: int, col: int) -> int | None:
        hit = np.flatnonzero((self.row == row) & (self.col == col))
        return int(hit[0]) if len(hit) else None


def auto_bars(n: int, group: int) -> int:
    """Groups a row so that a song of `n` beats is about square."""
    return max(1, int(round(np.sqrt(max(n, 1)) / max(group, 1))))


def _runs(parts: np.ndarray | None, n: int) -> list[tuple[int, int, int]]:
    """(first, end, letter) of each run of one letter; one run of letter −1 without parts."""
    if parts is None or not n:
        return [(0, n, -1)] if n else []
    lab = np.asarray(parts)
    firsts = np.r_[0, np.flatnonzero(np.diff(lab)) + 1]
    ends = np.r_[firsts[1:], n]
    return [(int(a), int(b), int(lab[a])) for a, b in zip(firsts, ends)]


def by_parts(n: int, parts: np.ndarray | None, group: int, count: np.ndarray, bars: int = 0) -> Layout:
    """Rows of `bars` groups (0: `auto_bars`), each part on new rows, its first beat at its place (`count`:
    the beats' running number, `rhythm_wheel.Wheel.count`)."""
    L = max(1, int(group))
    width = L * (bars if bars > 0 else auto_bars(n, L))
    row, col = np.zeros(n, np.int64), np.zeros(n, np.int64)
    margins, r = [], 0
    for a, e, letter in _runs(parts, n):
        margins.append((r, letter))
        k = count[a:e] - count[a] + count[a] % L
        row[a:e] = r + k // width
        col[a:e] = k % width
        r += int(k[-1] // width) + 1
    return Layout(row=row, col=col, rows=r, width=width, group=L, by_parts=True, margins=margins)


def sequential(n: int, width: int) -> Layout:
    """Beat b in row ⌊b / width⌋ and column b mod width."""
    w = int(np.clip(width, 1, MAX_WIDTH))
    b = np.arange(n)
    return Layout(row=b // w, col=b % w, rows=int(-(-n // w)), width=w, group=0, by_parts=False, margins=[])


def suggested_lengths(group: int, period: int | None) -> list[int]:
    """Row lengths worth trying: the group times 1, 2, 4 and 8, and the song's repeat period."""
    out = [group * k for k in LENGTH_GROUPS if group * k <= MAX_WIDTH]
    if period and 1 < period <= MAX_WIDTH and period not in out:
        out.append(int(period))
    return sorted(out)


# --- values ---------------------------------------------------------------------------------------

def _speed(emb, sl: slice) -> np.ndarray:
    x = np.asarray(emb.coords[sl], np.float64)
    d = np.zeros(len(x))
    if len(x) > 1:
        d[1:] = np.linalg.norm(np.diff(x, axis=0), axis=1)
        d[0] = d[1]
    return d


def song_key(emb, track_id: int) -> tuple[np.ndarray, np.ndarray]:
    """The song's key track: each beat's place on the circle of fifths and its clarity."""
    sl = emb.rows(track_id)
    n = sl.stop - sl.start
    if getattr(emb, "pitch_classes", None) is None or not n:
        return np.zeros(n, np.int8), np.zeros(n, np.float32)
    return K.key_track(emb.pitch_classes[sl], np.array([0, n]), emb.silent[sl])


def raw_values(emb, track_id: int, key: str) -> np.ndarray:
    """(n,) the song's beats' values of a measure: an int for a category (state, part, key place; −1
    none), a float for a value (NaN none)."""
    sl = emb.rows(track_id)
    n = sl.stop - sl.start
    if key == "state":
        return np.asarray(emb.states[sl]).astype(np.int64) if emb.states is not None else np.full(n, -1)
    if key == "part":
        return np.asarray(emb.parts[sl]).astype(np.int64) if getattr(emb, "parts", None) is not None \
            else np.full(n, -1)
    if key in ("key", "clarity"):
        places, clarity = song_key(emb, track_id)
        return places.astype(np.int64) if key == "key" else clarity.astype(np.float64)
    if key == "speed":
        return _speed(emb, sl)
    return np.asarray(emb.scalar(key)[sl], np.float64)


def percentiles(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    lo, hi = float(np.percentile(v, LOW_Q)), float(np.percentile(v, HIGH_Q))
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def space_scale(emb, key: str) -> tuple[float, float]:
    """The 5th and 95th percentiles of a value measure over the space's audible beats."""
    audible = ~np.asarray(emb.silent, bool)
    if key == "clarity":
        return 0.0, 1.0
    if key == "speed":
        d = np.zeros(len(audible))
        d[1:] = np.linalg.norm(np.diff(np.asarray(emb.coords, np.float64), axis=0), axis=1)
        d[np.asarray(emb.offsets[:-1])] = np.nan        # no step between songs
        return percentiles(d[audible])
    return percentiles(np.asarray(emb.scalar(key), np.float64)[audible])


def unit(values: np.ndarray, audible: np.ndarray, scale: tuple[float, float] | None = None) -> np.ndarray:
    """Values scaled to 0–1 by `scale` (None: the 5th and 95th percentiles of the audible beats given),
    clipped; NaN stays NaN."""
    v = np.asarray(values, np.float64)
    lo, hi = scale if scale is not None else percentiles(v[np.asarray(audible, bool)])
    return np.clip((v - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


# --- a measure of the tapestry ---------------------------------------------------------------------

def recurring_rows(states: np.ndarray, parts: np.ndarray | None, group: int, count: np.ndarray) -> float:
    """The share of full rows of one group (by parts) that agree with another row of the song in at
    least `RECUR_AGREE` of their cells; NaN with fewer than two."""
    n = len(states)
    lay = by_parts(n, parts, group, count, bars=1)
    rows = []
    for r in range(lay.rows):
        idx = np.flatnonzero(lay.row == r)
        if len(idx) == group:
            rows.append(np.asarray(states)[idx])
    if len(rows) < 2:
        return float("nan")
    R = np.array(rows)
    agree = np.zeros((len(R), len(R)))
    for c in range(group):          # cell by cell: memory stays (rows × rows)
        agree += R[:, None, c] == R[None, :, c]
    agree /= group
    np.fill_diagonal(agree, 0.0)
    return float(np.mean(agree.max(axis=1) >= RECUR_AGREE))
