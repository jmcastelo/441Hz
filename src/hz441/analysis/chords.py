"""A song's repeats, found as the user chooses: the portrait's chords.

A chord joins a passage to its return: a run of beats that comes back later as a run, read from the
song's recurrence plot **R** in a space (`recurrence`). R[i, j] is set when beats i and j lie within a
threshold ε of each other, ε chosen per song so that a share of the pairs recur (**threshold**), and
|i − j| is at least the Theiler window. A passage that returns k beats later draws a diagonal line at
lag k. `ChordOptions` holds how the lines are read, each option with a default from M32's spike
(real songs against the same beats shuffled, which keeps every sound and destroys every passage):

1. **R** at the threshold (default 5 %, the share M28's measures use);
2. the cells of held sounds dropped (**held**): *blocks*, every cell on a vertical or horizontal
   line of at least `recurrence.LMIN` (REP's rule, M29's chords); *stays* (the default), only a
   block that reaches the Theiler band, a beat recurring with every beat after it up to j, which is a
   sound held on (a block away from the band is a held passage that comes back); *keep*, none;
3. along each diagonal, gaps of at most **gap** unset cells between set ones filled (default 1: one
   beat placed off or changed no longer ends a line; 2 or more invents repeats in shuffled songs);
4. the runs of at least **line** cells along the diagonals; a run at lag k from beat i, L cells
   long, gives the returns (i + mk, i + (m + 1)k) of min(k, L − mk) beats, m = 0, 1, …, so that a
   loop is joined copy to copy; those of at least **shortest** beats kept; with **show** *next*,
   only lags within **tolerance** of **lag** (0: the song's repeat period);
5. merged where both passages overlap (`portrait.merge_chords`), and the **most** longest kept.

With *blocks*, no gap, line 4 and shortest 8 the returns are M29's (`portrait.repeat_chords`, which
took the 40 longest before merging). **lighten** and **opacity** are for drawing. No Qt.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

import numpy as np

from . import recurrence as R
from .portrait import Chord, ChordBand, merge_chords

SHOWS = ("off", "all", "next")
HELD = ("blocks", "stays", "keep")
LIMITS = {                       # (lowest, highest) of each numeric option, as the panel offers them
    "rate": (0.01, 0.20),
    "gap": (0, 4),
    "line": (2, 16),
    "shortest": (4, 64),
    "lag": (0, 256),             # 0: the repeat period; else 4 at least
    "tolerance": (0, 4),
    "most": (5, 200),
    "lighten": (0.0, 1.0),
    "opacity": (0.2, 1.0),
}


@dataclass(frozen=True)
class ChordOptions:
    show: str = "all"            # off, all (every repeat), next (each repeat to the next: one lag apart)
    rate: float = R.RATE         # the threshold: the share of the pairs of beats that recur
    held: str = "stays"          # blocks, stays, keep
    gap: int = 1                 # gaps bridged inside a diagonal, beats
    line: int = R.LMIN           # the shortest diagonal run counted, beats
    shortest: int = 8            # the shortest repeat drawn, beats
    lag: int = 0                 # with show "next": the lag, beats (0: the song's repeat period)
    tolerance: int = 1           # … and how far from it a lag may be
    most: int = 40               # the longest bands kept, after merging
    lighten: float = 0.6         # drawing: the bands' lightness lifted this far towards LIGHT
    opacity: float = 0.72        # drawing: the bands' opacity

    def valid(self) -> ChordOptions:
        """The options with every value in its range (an unknown choice back to its default)."""
        d = ChordOptions()
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "show":
                v = v if v in SHOWS else d.show
            elif f.name == "held":
                v = v if v in HELD else d.held
            else:
                lo, hi = LIMITS[f.name]
                v = type(getattr(d, f.name))(min(max(v, lo), hi))
            out[f.name] = v
        if 0 < out["lag"] < 4:
            out["lag"] = 4
        return ChordOptions(**out)

    def changed(self) -> dict:
        """The options that differ from the defaults, name → value."""
        d = asdict(ChordOptions())
        return {k: v for k, v in asdict(self).items() if v != d[k]}

    def detection(self) -> ChordOptions:
        """These options with the drawing ones at their defaults: what the chords found depend on."""
        d = ChordOptions()
        return replace(self, lighten=d.lighten, opacity=d.opacity)


LEGACY = ChordOptions(held="blocks", gap=0, line=R.LMIN, shortest=8)   # M29's rule


@dataclass
class SongDistances:
    """A song's beat-to-beat distances in a space, kept so that the chords can be found again as the
    options change: the audible beats' rows, the song's first row and length, the (n, n) distances."""
    rows: np.ndarray
    start: int
    beats: int
    d: np.ndarray


@dataclass
class Found:
    """The chords drawn and how many repeats they came from."""
    bands: list[ChordBand]       # in the song's beats, longest first
    repeats: int                 # returns found before merging
    coverage: float              # the share of the song's beats in a band's passage or return
    lag: int | None              # with show "next", the lag used (None: no period)


def song_distances(emb, track_id: int) -> SongDistances | None:
    """The distances between a song's audible beats in a space; None for a song with fewer than
    `recurrence.MIN_BEATS` or more than `recurrence.MAX_BEATS` of them, as its recurrence."""
    sl = emb.rows(track_id)
    rows = np.arange(sl.start, sl.stop)
    rows = rows[~np.asarray(emb.silent[rows], bool)]
    if not R.MIN_BEATS <= len(rows) <= R.MAX_BEATS:
        return None
    return SongDistances(rows=rows, start=int(sl.start), beats=int(sl.stop - sl.start),
                         d=R.distances(emb.coords[rows]))


def _ranges(starts: np.ndarray, ends: np.ndarray, n: int) -> np.ndarray:
    """(n, n) bool: in column c, the rows starts[c] ≤ row < ends[c]."""
    m = np.zeros((n + 1, n), np.int32)
    cols = np.arange(n)
    ok = ends > starts
    np.add.at(m, (starts[ok], cols[ok]), 1)
    np.add.at(m, (ends[ok], cols[ok]), -1)
    return np.cumsum(m, axis=0)[:n] > 0


def stays(r: np.ndarray, theiler: int = R.THEILER) -> np.ndarray:
    """(n, n) bool, symmetric: the cells (i, j) reached from i by staying, R[i + theiler … j, i] all set,
    or from j back, R[i … j − theiler, j] all set; a block that reaches the Theiler band."""
    n = len(r)
    if n <= theiler:
        return np.zeros((n, n), bool)
    runs = R._run_lengths(r)                                # vertical run lengths
    cols = np.arange(n)
    below = cols + theiler                                  # the first row after the band, under i
    has = below < n
    down = np.zeros(n, np.int64)
    down[has] = runs[below[has], cols[has]]                 # a run there starts there (the band is unset)
    lower = _ranges(np.where(has, below, n), np.where(has, below + down, n), n)
    above = cols - theiler                                  # the last row before the band, over j
    has = above >= 0
    up = np.zeros(n, np.int64)
    up[has] = runs[above[has], cols[has]]                   # … and ends there
    upper = _ranges(np.where(has, above - up + 1, 0), np.where(has, above + 1, 0), n)
    held = lower | upper
    return held | held.T


def bridge(s: np.ndarray, gap: int) -> np.ndarray:
    """`s` with every run of at most `gap` unset cells along axis 0 that has set cells on both sides
    filled."""
    if gap <= 0 or not s.any():
        return s
    n = len(s)
    idx = np.arange(n)[:, None]
    last = np.maximum.accumulate(np.where(s, idx, -1), axis=0)                 # the set cell at or above
    nxt = np.minimum.accumulate(np.where(s, idx, n)[::-1], axis=0)[::-1]       # … at or below
    return s | ((last >= 0) & (nxt < n) & (nxt - last - 1 <= gap))


def held_cells(r: np.ndarray, held: str) -> np.ndarray:
    """(n, n) bool, symmetric: the recurrences of `r` that the rule `held` drops as held sounds (step 2):
    *blocks*, those on a vertical or horizontal line of at least `recurrence.LMIN`; *stays*, those of a
    block that reaches the Theiler band (`stays`); *keep*, none."""
    r = np.asarray(r, bool)
    if held == "blocks":
        on = R._run_lengths(r) >= R.LMIN
        return (on | on.T) & r
    if held == "stays":
        return stays(r) & r
    return np.zeros_like(r)


def repeats(r: np.ndarray, opts: ChordOptions, period: int | None = None, split: bool = True) -> list[Chord]:
    """The returns in a recurrence plot `r` (indices into its beats), longest first, read as `opts`
    says (the module's steps 2–4); `period`, the song's repeat period, for show "next" with lag 0.
    `split`: a run longer than its lag also gives its later copies (false: only the first, as M29)."""
    n = len(r)
    if n <= R.THEILER:
        return []
    base = R._sheared(r & ~held_cells(r, opts.held))
    base[:, :R.THEILER] = False
    base = bridge(base, opts.gap)
    runs = R._run_lengths(base)
    top = np.zeros_like(runs)
    top[1:] = runs[:-1]
    ii, kk = np.nonzero((runs >= opts.line) & (top == 0))  # each run's first cell, (beat, lag)
    lengths = runs[ii, kk]
    if opts.show == "next":
        lag = opts.lag or period
        if not lag:
            return []
        keep = np.abs(kk - lag) <= opts.tolerance
        ii, kk, lengths = ii[keep], kk[keep], lengths[keep]
    out = []
    for i, k, run in zip(ii.tolist(), kk.tolist(), lengths.tolist()):
        m = 0
        while m * k < run and (split or m == 0):
            beats = min(k, run - m * k)
            if beats >= opts.shortest and i + (m + 1) * k + beats <= n:
                out.append(Chord(first=i + m * k, second=i + (m + 1) * k, beats=beats))
            m += 1
    order = sorted(range(len(out)), key=lambda o: -out[o].beats)    # stable: as M29 for ties
    return [out[o] for o in order]


def find(sd: SongDistances | None, opts: ChordOptions, period: int | None = None) -> Found:
    """The chords of a song (`song_distances`) as `opts` says, in the song's beats: merged, the
    `most` longest kept; nothing when shown off or the song was not measured."""
    lag = (opts.lag or period) if opts.show == "next" else None
    if sd is None or opts.show == "off":
        return Found([], 0, 0.0, lag)
    r, _ = R.threshold(sd.d, opts.rate)
    found = repeats(r, opts, period)
    rows = sd.rows - sd.start
    song = [Chord(first=int(rows[c.first]), second=int(rows[c.second]), beats=c.beats) for c in found]
    bands = [b for b in merge_chords(song) if b.b1 <= sd.beats][:opts.most]
    cover = np.zeros(sd.beats, bool)
    for b in bands:
        cover[b.a0:b.a1] = True
        cover[b.b0:b.b1] = True
    return Found(bands=bands, repeats=len(found), coverage=float(cover.mean()) if sd.beats else 0.0, lag=lag)
