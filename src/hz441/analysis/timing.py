"""The timing of a song's beats: its **pulse jitter** (M37).

A beat starts at its hit, to a few ms (`features.beats`), so how evenly a song is played can be
measured. *Unsteadiness* (`analysis.song_stats`) mixes two things: the tempo's changes, slow, and each
beat falling a little early or late, quick. The **jitter** is the second alone: how far a beat falls
from where the beats round it say it should.

For beat b, with the clear beats within `NEAR` beats on either side at offsets x_j (in beats) and times
t_j, a straight line t = f + s·x is fitted by least squares; its value at x = 0 is where the beat was
due, for a tempo that is even over those beats. The deviation t_b − f is divided by
sqrt(1 + 1/n + x̄²/Σ(x_j − x̄)²), because the line is itself fitted to beats that jitter: for
independent jitter of spread σ, the deviations then have the spread σ. The song's jitter is their
robust spread, 1.4826 times the median absolute deviation, in milliseconds.

Only beats that start at a clear hit count, inside the pulse (`TrackFeatures.ends` leaves out the
lead-in and the end), where the beats round them keep one length to within `EVEN` (a missed beat or a
change of tempo is not jitter) and with clear beats on both sides. A song with fewer than `MIN_BEATS`
such beats, or fewer than `MIN_CLEAR` of its beats at clear hits, has none (NaN).
"""

from __future__ import annotations

import numpy as np

NEAR = 4            # beats on either side that say where a beat was due
EVEN = 0.25         # the beats round it are within this share of their median length
MIN_BEATS = 40      # beats a song needs for its jitter
MIN_CLEAR = 0.5     # and the least share of its beats at clear hits


def pulse(starts: np.ndarray, hits: np.ndarray, ends: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The starts and hits of the beats inside the pulse."""
    first, last = int(ends[0]), len(starts) - int(ends[1])
    return np.asarray(starts, np.float64)[first:last], np.asarray(hits, bool)[first:last]


def deviations(starts: np.ndarray, hits: np.ndarray, near: int = NEAR) -> np.ndarray:
    """How late (s, below 0 early) each beat falls after where the clear beats round it say it was
    due; NaN where that cannot be said."""
    t, hits = np.asarray(starts, np.float64), np.asarray(hits, bool)
    n, out = len(t), np.full(len(t), np.nan)
    if n < 2 * near + 1:
        return out
    window = np.lib.stride_tricks.sliding_window_view
    at = np.arange(near, n - near)
    lengths = window(np.diff(t), 2 * near)
    middle = np.median(lengths, axis=1)
    x = np.arange(-near, near + 1, dtype=np.float64)
    use = window(hits, 2 * near + 1) & (x != 0)
    least = max(1.0, near / 2)
    ok = (hits[at] & (lengths.max(1) <= (1 + EVEN) * middle) & (lengths.min(1) >= (1 - EVEN) * middle)
          & (use[:, :near].sum(1) >= least) & (use[:, near + 1:].sum(1) >= least))
    at, use = at[ok], use[ok].astype(np.float64)
    y = window(t, 2 * near + 1)[ok] - t[at, None]              # relative to the beat itself
    count = use.sum(1)
    x_mean, y_mean = use @ x / count, (use * y).sum(1) / count
    dx = (x - x_mean[:, None]) * use
    spread = (dx ** 2).sum(1)
    due = y_mean - (dx * y).sum(1) / spread * x_mean
    out[at] = -due / np.sqrt(1 + 1 / count + x_mean ** 2 / spread)
    return out


def jitter(starts: np.ndarray, hits: np.ndarray, ends: tuple[int, int] = (0, 0)) -> float:
    """A song's pulse jitter in ms (NaN: too few clear beats)."""
    if len(hits) != len(starts):                      # features without hits
        return float("nan")
    t, hits = pulse(starts, hits, ends)
    if len(t) < MIN_BEATS or hits.mean() < MIN_CLEAR:
        return float("nan")
    d = deviations(t, hits)
    d = d[np.isfinite(d)]
    if len(d) < MIN_BEATS:
        return float("nan")
    return float(1000 * 1.4826 * np.median(np.abs(d - np.median(d))))
