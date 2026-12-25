"""How a song returns and stays: its recurrence plot and recurrence quantification (RQA), in a space.

A song in a space is a trajectory, one point a beat. Its **recurrence plot** (Eckmann, Kamphorst &
Ruelle 1987) marks the pairs of audible beats whose distance is at most a threshold ε, leaving out
the pairs closer in time than the **Theiler window** (`THEILER` beats: a sound that continues is
trivially near itself). ε is chosen per song, so that a fixed share of the pairs recur (`RATE`, the
recurrence rate): every song's plot has the same density, and its texture says how it returns.

Its quantification (Zbilut & Webber 1992; Marwan et al. 2007), with lines of at least `LMIN` beats:

- **DET**: the share of the recurrences lying on diagonal lines, passages that come back as
  passages. A held sound draws a filled block, whose diagonals count too, so DET mixes loops with
  stays; it is kept for the docs and tests.
- **REP** (*Repeats*): the share of the recurrences on diagonal lines that are not also on a
  vertical or a horizontal line, the loops without the blocks. 0.85 for a synthetic loop, 0.00 for
  held sounds and for a random walk (whose DET is 0.98 and 0.90). M28's second spike (535 songs, the
  *all* space): 0.02 / 0.06 / 0.15 (10th / median / 90th percentile), artist η² 0.47.
- **LAM** (*Stays*): the share on vertical lines, staying in one sound (drones, pedals, held
  chords). 0.02 / 0.12 / 0.32, η² 0.31; it runs against REP (ρ −0.51).
- **L** (*Repeat length*): the mean length of the diagonal lines, in beats; 4.7 / 5.5 / 6.9.

Two readings for one song: its **repeat period**, the lag of the most prominent peak of the
recurrence rate by lag RR(τ) (often 8, 16 or 32 beats: a riff, a verse; a divisor nearly as
prominent wins, since a loop recurs at every multiple of its period), and its **longest
return**, the longest diagonal run of REP's points counted only up to its lag, so that a riff
repeated bar after bar (a vamp, a line overlapping its own copy) does not count as one long return.

Every measure works in whichever space it is given; the parameters are the same in all, since the
per-song threshold adapts to each space's scale. Songs with fewer than `MIN_BEATS` or more than
`MAX_BEATS` audible beats are not measured (the full matrix is kept, so that L stays in beats).
No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import as_strided

RATE = 0.05           # recurrence rate: the share of the pairs of beats that recur
THEILER = 4           # pairs of beats closer than this in time are left out
LMIN = 4              # shortest diagonal or vertical line, in beats (a bar)
WINDOW = 64           # beats in a window of the windowed measures
WINDOW_STEP = 4       # one window every this many beats
MIN_BEATS = 64        # audible beats a song needs
MAX_BEATS = 5000      # audible beats measured whole at most (distances in float32: 100 MB)
PERIOD_MIN = 4        # the repeat period's shortest lag, in beats
PERIOD_MAX = 128      # … its longest (and at most a third of the song)
PERIOD_MEDIAN = 17    # lags in the running median a peak's prominence is measured against
FUNDAMENTAL = 0.9     # a divisor of the period this nearly as prominent is the period instead


@dataclass
class Measures:
    rep: float        # REP: share of recurrences on diagonals outside blocks (Repeats)
    lam: float        # LAM: share on vertical lines (Stays)
    length: float     # L: mean diagonal line length, beats (Repeat length)
    det: float        # DET: share on diagonal lines


@dataclass
class Return:
    beats: int        # its length, at most its lag
    first: int        # where its first copy starts (an index into the beats measured)
    second: int       # where its second copy starts

    @property
    def lag(self) -> int:
        return self.second - self.first


@dataclass
class Recurrence:
    """A song's (or a walk's) recurrence plot and its quantification, over its audible beats."""
    rows: np.ndarray            # (n,) the embedding rows measured, in order
    matrix: np.ndarray          # (n, n) bool recurrence plot, symmetric, the Theiler band empty
    eps: float                  # the threshold
    measures: Measures
    period: int | None          # repeat period, beats (None: no peak)
    longest: Return | None      # longest return (None: no loop points)


def distances(x: np.ndarray) -> np.ndarray:
    """(n, n) float32 Euclidean distances between the rows of `x`."""
    x = np.asarray(x, np.float32)
    sq = np.einsum("ij,ij->i", x, x)
    d = sq[:, None] + sq[None, :] - 2 * (x @ x.T)
    np.maximum(d, 0, out=d)
    return np.sqrt(d, out=d)


def recurrence(x: np.ndarray, rate: float = RATE, theiler: int = THEILER) -> tuple[np.ndarray, float]:
    """The recurrence plot of the trajectory `x` (n, k) at recurrence rate `rate`, and its threshold:
    (R, ε), R[i, j] when ‖x_i − x_j‖ ≤ ε and |i − j| ≥ `theiler`."""
    return threshold(distances(x), rate, theiler, copy=False)


def threshold(d: np.ndarray, rate: float = RATE, theiler: int = THEILER,
              copy: bool = True) -> tuple[np.ndarray, float]:
    """The recurrence plot from the distances `d` (n, n) at recurrence rate `rate`, and its threshold
    ε; `d` is left as it was unless `copy` is false (the Theiler band is overwritten with ∞)."""
    if copy:
        d = d.copy()
    n = len(d)
    flat = d.reshape(-1)
    for k in range(-(theiler - 1), theiler):               # the Theiler band: never recurrent
        if abs(k) < n:
            start = k if k >= 0 else -k * n
            flat[start::n + 1][:n - abs(k)] = np.inf
    pairs = n * n - sum(n - abs(k) for k in range(-(theiler - 1), theiler) if abs(k) < n)
    if pairs <= 0:
        return np.zeros((n, n), bool), float("nan")
    q = max(0, int(round(rate * pairs)) - 1)
    eps = float(np.partition(flat, q)[q])
    return d <= eps, eps


def pairs(r: np.ndarray, beats: np.ndarray | None = None) -> np.ndarray:
    """(2, m) the pairs of beats i < j that recur in a plot, which has a row for each of `beats` (rising; default: 0, 1, …)."""
    found = np.array(np.nonzero(np.triu(r, 1)), np.int32)
    return found if beats is None else np.asarray(beats, np.int32)[found]


def shares(found: np.ndarray, cuts: np.ndarray, beats: int) -> np.ndarray:
    """(k, k) a plot of so many `beats` made small: which share of the pairs between two `cuts` (rising, from each to the next)
    across and down are among those `found` (`pairs`). To take one pair of them all would lose thin lines, and to light a point
    for any of them would light everything in a long song."""
    cuts, k = np.asarray(cuts, np.int64), len(cuts)
    at = np.searchsorted(cuts, found, side="right") - 1
    there = (at >= 0).all(axis=0)
    count = np.bincount(at[0][there] * k + at[1][there], minlength=k * k).reshape(k, k)
    size = np.diff(np.append(cuts, beats)).astype(np.float32)
    return ((count + count.T) / size[:, None] / size).astype(np.float32)


def _run_lengths(m: np.ndarray) -> np.ndarray:
    """For a 2-D bool array, the length of the vertical run (along axis 0) each true cell lies on;
    zero elsewhere."""
    n, k = m.shape
    padded = np.zeros((k, n + 1), bool)
    padded[:, :n] = m.T                                     # one column a row, a gap after each
    flat = padded.reshape(-1)
    edges = np.diff(flat.astype(np.int8), prepend=0, append=0)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    lengths = ends - starts
    out = np.zeros(flat.size, np.int32)
    out[flat] = np.repeat(lengths, lengths)
    return out.reshape(k, n + 1)[:, :n].T


def _sheared(m: np.ndarray) -> np.ndarray:
    """The upper triangle's diagonals as columns: S[i, k] = m[i, i + k] (0 past the edge), a copy."""
    n = len(m)
    padded = np.zeros((n, 2 * n), m.dtype)
    padded[:, :n] = m
    s0, s1 = padded.strides
    return np.array(as_strided(padded, shape=(n, n), strides=(s0 + s1, s1)))


def _lines(r: np.ndarray, lmin: int):
    """(diagonal run lengths on the upper triangle's diagonals as S[i, k], the vertical-or-horizontal
    line mask in the same sheared coordinates, vertical run lengths)."""
    vertical = _run_lengths(r)
    on_vertical = vertical >= lmin
    blocks = on_vertical | on_vertical.T                    # on a vertical or a horizontal line
    diag = _run_lengths(_sheared(r))
    diag[:, 0] = 0                                          # the main diagonal is not a line
    return diag, _sheared(blocks), vertical


def rqa(r: np.ndarray, lmin: int = LMIN) -> Measures:
    """REP, LAM, L and DET of a symmetric recurrence plot (see the module); all 0 without recurrences."""
    r = np.asarray(r, bool)
    total = int(r.sum())
    if total == 0:
        return Measures(0.0, 0.0, 0.0, 0.0)
    diag, blocks, vertical = _lines(r, lmin)
    on_diag = diag >= lmin
    upper = total / 2
    lines = _run_starts(diag, lmin)
    lam = float((vertical >= lmin).sum() / total)
    det = float(on_diag.sum() / upper)
    rep = float((on_diag & ~blocks).sum() / upper)
    return Measures(rep=rep, lam=lam, length=float(lines.mean()) if len(lines) else 0.0, det=det)


def _run_starts(lengths: np.ndarray, lmin: int) -> np.ndarray:
    """The lengths of the runs (one entry a run) of at least `lmin`, from a per-cell run-length array
    laid out along axis 0."""
    top = np.zeros_like(lengths)
    top[1:] = lengths[:-1]
    first = (lengths >= lmin) & (top == 0)                  # a run's first cell
    return lengths[first]


def rate_by_lag(r: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """RR(τ) for τ = 0 … `max_lag`: the share of the pairs of beats τ apart that recur."""
    n = len(r)
    max_lag = n - 1 if max_lag is None else min(max_lag, n - 1)
    return np.array([np.diagonal(r, t).mean() for t in range(max_lag + 1)])


def repeat_period(r: np.ndarray, lo: int = PERIOD_MIN, hi: int = PERIOD_MAX,
                  median: int = PERIOD_MEDIAN, fundamental: float = FUNDAMENTAL) -> int | None:
    """The lag of RR(τ)'s most prominent peak in `lo` ≤ τ ≤ min(`hi`, n / 3), prominence being the
    excess over a running median of `median` lags; None when no lag stands above its median. A loop
    recurs at every multiple of its period, so the shortest divisor of that lag (at least `lo`) whose
    peak is at least `fundamental` times as prominent is taken instead, as pitch trackers avoid
    octave errors."""
    n = len(r)
    top = min(hi, n // 3)
    if top < lo:
        return None
    half = median // 2
    rr = rate_by_lag(r, top + half)
    excess = np.full(len(rr), -np.inf)
    for t in range(lo, top + 1):
        excess[t] = rr[t] - np.median(rr[max(lo, t - half):t + half + 1])
    t = int(np.argmax(excess))
    if excess[t] <= 0:
        return None
    for d in range(lo, t):
        if t % d == 0 and excess[d] >= fundamental * excess[t]:
            return d
    return t


def longest_return(r: np.ndarray, lmin: int = LMIN) -> Return | None:
    """The longest diagonal run of REP's points (on diagonal lines of at least `lmin`, off the blocks),
    each counted only up to its lag; None when there are none."""
    r = np.asarray(r, bool)
    if not r.any():
        return None
    diag, blocks, _ = _lines(r, lmin)
    loops = (diag >= lmin) & ~blocks
    if not loops.any():
        return None
    runs = _run_lengths(loops)                              # runs of loop points along each diagonal
    lag = np.arange(len(r))[None, :]
    top = np.zeros_like(runs)
    top[1:] = runs[:-1]
    first = (runs > 0) & (top == 0)
    counted = np.where(first, np.minimum(runs, lag), 0)
    i, k = np.unravel_index(int(np.argmax(counted)), counted.shape)
    return Return(beats=int(counted[i, k]), first=int(i), second=int(i + k))


def windowed(r: np.ndarray, window: int = WINDOW, step: int = WINDOW_STEP, lmin: int = LMIN
             ) -> tuple[np.ndarray, np.ndarray]:
    """REP and LAM over `window`-beat windows of a recurrence plot (one every `step` beats, at the
    song's own threshold), interpolated to every beat from the windows' centres."""
    n = len(r)
    if n < window:
        return np.full(n, np.nan), np.full(n, np.nan)
    starts = np.arange(0, n - window + 1, step)
    if starts[-1] != n - window:
        starts = np.append(starts, n - window)
    vals = np.array([(m.rep, m.lam) for m in (rqa(r[s:s + window, s:s + window], lmin) for s in starts)])
    centres = starts + (window - 1) / 2
    beats = np.arange(n)
    return np.interp(beats, centres, vals[:, 0]), np.interp(beats, centres, vals[:, 1])


def measure(x: np.ndarray, rows: np.ndarray | None = None) -> Recurrence | None:
    """Everything above for a trajectory `x` (its audible beats, in order); None when it is shorter
    than `MIN_BEATS` or longer than `MAX_BEATS`."""
    n = len(x)
    if n < MIN_BEATS or n > MAX_BEATS:
        return None
    r, eps = recurrence(x)
    return Recurrence(rows=np.arange(n) if rows is None else np.asarray(rows), matrix=r, eps=eps,
                      measures=rqa(r), period=repeat_period(r), longest=longest_return(r))


def rows_rqa(emb, rows) -> Recurrence | None:
    """The recurrence of some rows of a space (a walk's beats in play order), its silent beats left out."""
    rows = np.asarray(rows, np.int64)
    rows = rows[~emb.silent[rows]]
    return measure(emb.coords[rows], rows)


def song_rqa(emb, track_id: int) -> Recurrence | None:
    """The recurrence of a song in a space, over its audible beats."""
    sl = emb.rows(track_id)
    return rows_rqa(emb, np.arange(sl.start, sl.stop))


def song_pairs(emb, track_id: int) -> np.ndarray | None:
    """The `pairs` of the song's beats that recur in a space, at `RATE`: its plot alone, not measured. None where `measure` is."""
    sl = emb.rows(track_id)
    audible = np.flatnonzero(~np.asarray(emb.silent[sl], bool))
    if not MIN_BEATS <= len(audible) <= MAX_BEATS:
        return None
    return pairs(recurrence(emb.coords[sl][audible])[0], audible)


def windowed_track(x: np.ndarray, audible: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """REP and LAM over `WINDOW`-beat windows for every row of a trajectory `x` (a song's beats, or a
    walk's in play order), from the recurrence plot of its audible rows at its own threshold; NaN at
    silent rows, and everywhere for a trajectory with fewer than `MIN_BEATS` or more than `MAX_BEATS`
    audible rows."""
    n = len(x)
    audible = np.ones(n, bool) if audible is None else np.asarray(audible, bool)
    rep, lam = np.full(n, np.nan), np.full(n, np.nan)
    m = int(audible.sum())
    if m < MIN_BEATS or m > MAX_BEATS:
        return rep, lam
    r, _ = recurrence(np.asarray(x)[audible])
    rep[audible], lam[audible] = windowed(r)
    return rep, lam
