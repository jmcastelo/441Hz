"""How many beats a song's rhythm takes to come round (M38): the group a rhythm wheel and a tapestry
fold on.

A return map draws a series against itself some steps later; where the lag is the period, every point
falls on the diagonal. The series here is the rhythm itself: each beat's groove (its hits at 8 places,
`Embedding.percussive`), less the song's mean groove, so that what every beat shares says nothing. The
**likeness** at lag l is the mean product of the grooves of beats l apart, each about one long: high
where the rhythm has come round.

A pattern of L beats lifts the likeness at L, 2L, 3L… above the lags between. So a group's **rise** is
the likeness at its multiples (to `LAGS` beats) less the mean of the lags on either side, averaged. It is
measured on the whole song and on `STRETCHES` stretches of it, whose mean over its standard error says how
sure it is. The group is the one of `CYCLES` with the largest rise if it is sure enough, and 4 otherwise:
4 is by far the most common, so another needs evidence, and 5 and 7 a clear rise as well.

Where the tracked beats go twice as fast as the metre, only twice the cycle comes round on a beat (Roopak
taal's 7 as 14): 10 and 14 are then tried against the lags two beats away, which an alternation of strong
and weak beats leaves alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAGS = 24               # beats: the longest lag looked at
STRETCHES = 8           # stretches of the song that must agree
CYCLES = (3, 4, 5, 7)   # beats a cycle may have
USUAL = 4               # …and has unless another stands out
SURE = 2.0              # standard errors a rise needs
SURE_DOUBLE = 3.0       # …of a cycle that comes round every other time only
RISE = 0.06             # the least rise of a rarer cycle (5, 7, and their doubles)
MIN_BEATS = 48          # counted beats a song needs


@dataclass
class Pattern:
    group: int                  # beats a group
    likeness: np.ndarray        # (LAGS,) of beats 1, 2… LAGS apart (NaN: song too short)
    found: bool                 # the group stands out (else it is the usual one by default)


def likeness(groove: np.ndarray, counted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The likeness of beats 0 … LAGS + 2 apart (0: NaN), over the song (LAGS + 3,) and in each stretch of
    it (STRETCHES, LAGS + 3), from the beats `counted`; NaN where too few pairs."""
    n, top = len(groove), LAGS + 3
    whole, parts = np.full(top, np.nan), np.full((STRETCHES, top), np.nan)
    counted = np.asarray(counted, bool)
    if counted.sum() < MIN_BEATS:
        return whole, parts
    z = np.asarray(groove, np.float64)
    z = z - z[counted].mean(axis=0)
    size = np.linalg.norm(z, axis=1)
    usual = float(np.median(size[counted]))
    z = z / (size + 0.3 * usual + 1e-9)[:, None]        # a beat near the mean groove says little: kept small
    edges = np.linspace(0, n, STRETCHES + 1).astype(int)
    for lag in range(1, min(top, n)):
        both = counted[lag:] & counted[:-lag]
        s = (z[lag:] * z[:-lag]).sum(axis=1)
        if both.sum() >= MIN_BEATS // 2:
            whole[lag] = s[both].mean()
        for i in range(STRETCHES):
            part = slice(edges[i], edges[i + 1])
            if both[part].sum() > 4:
                parts[i, lag] = s[part][both[part]].mean()
    return whole, parts


def rise(like: np.ndarray, cycle: int, beside: int = 1) -> np.ndarray:
    """How far the likeness (…, lags) at the multiples of `cycle` stands above the lags `beside` them."""
    at = np.arange(cycle, LAGS + 1, cycle)
    return (like[..., at] - 0.5 * (like[..., at - beside] + like[..., at + beside])).mean(axis=-1)


def _rises(whole: np.ndarray, parts: np.ndarray, double: bool) -> dict[int, tuple[float, float]]:
    """{cycle: (its rise over the song, in standard errors over the stretches)}."""
    out = {}
    for c in CYCLES:
        args = (2 * c, 2) if double else (c, 1)
        r = rise(parts, *args)
        r = r[np.isfinite(r)]
        sure = float(r.mean() / (r.std(ddof=1) / np.sqrt(len(r)) + 1e-9)) if len(r) > 3 else 0.0
        out[c] = float(rise(whole, *args)), sure
    return out


def beat_pattern(groove: np.ndarray, counted: np.ndarray) -> Pattern:
    """A song's group of beats, from its grooves (beats, places) and the beats that count."""
    whole, parts = likeness(groove, counted)
    curve = whole[1:LAGS + 1]
    if not np.isfinite(whole[1:]).all():
        return Pattern(USUAL, curve, False)
    plain = _rises(whole, parts, False)
    best = max(CYCLES, key=lambda c: plain[c][0])
    stands = plain[best][1] > SURE and (best in (3, USUAL) or plain[best][0] > RISE)
    if stands and best != USUAL:
        return Pattern(best, curve, True)
    # Beats that alternate raise 4 as well, so a doubled cycle is looked for before settling for it.
    double = _rises(whole, parts, True)
    twice = max(CYCLES, key=lambda c: double[c][0])
    if twice in (5, 7) and double[twice][1] > SURE_DOUBLE and double[twice][0] > RISE:
        return Pattern(2 * twice, curve, True)
    return Pattern(USUAL, curve, bool(stands))
