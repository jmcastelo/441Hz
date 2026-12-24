"""A song's chords read with the help of its other rounds (M47).

A tune mostly comes round: the verses of a song, the choruses of a jazz standard and the twelve bars of a blues go through
the same chords again and again, while the players hide them in another way each time. So what the other rounds say at the
same place helps to read a beat.

Where they are is found from the chords themselves. With p_b the chances of the 25 plain chords at beat b, read a first time,
two places of the song **agree** by

    G(b, b') = mean over k = −32 … 32 (k ≠ 0) of p_{b+k} · p_{b'+k} ,

the chance of the same chord along the 64 beats around them. A tune that comes round makes a ridge: G is high at one
distance and lower at the next ones, whereas a song that rests on a few chords is much alike everywhere. The ridge

    R(b, b') = G(b, b') − mean of G(b, b' − 8 … b' + 8)

tells the two apart. The `BEST` highest above `LEAST`, at least `APART` beats away, are averaged with their ridges as weights, and count
the more the less sure the beat is by itself:

    s'_b = (s_b + λ_b · s̄_b) / √(1 + λ_b) ,      λ_b = 1 − max_c p_b(c) ,

where s are the logarithms of the chances of whatever chords the reader tells apart. The root keeps the certainties about as
honest as they were. Tried in New ideas §13.12. No Qt.
"""

from __future__ import annotations

import numpy as np
from numba import njit

AROUND = 32             # beats before and after that must agree
WHOLE = 48              # beats: at the ends of a song, a shorter stretch counts in proportion
RIVALS = 8              # beats before and after, over whose agreement a ridge rises
APART = 8               # beats: nearer ones are the same place
BEST = 3
LEAST = 0.05            # a lower ridge is chance: music that never comes round is left as it was read


def with_other_rounds(logp: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """(n, chords): the scores s' of every beat, from its logarithms of chances `logp` (n, chords) and the chances of the
    `plain` chords (n, 25), given the whole song."""
    if len(logp) <= APART:
        return np.asarray(logp, np.float64)
    other, weight = _others(np.asarray(logp, np.float64), np.ascontiguousarray(plain, np.float32))
    share = np.where(weight > 0, 1 - np.max(plain, axis=1), 0.0)[:, None]
    return (logp + share * other) / np.sqrt(1 + share)


@njit(cache=True, nogil=True)
def _others(logp: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the best other rounds say of each beat, (n, chords), and the sum of their ridges, 0 where there is none.
    Row by row, so that the memory grows with the song and not with its square."""
    n, m = p.shape
    by_chord = p.T.copy()
    ring = 2 * AROUND + 2
    same = np.zeros((ring, n), np.float32)          # p_i · p_j for the rows i − AROUND − 1 … i + AROUND
    along, agree = np.zeros(n), np.empty(n)         # the sum along the 65 beats; G
    out, weight = np.zeros(logp.shape), np.zeros(n)

    ready = min(AROUND, n)
    for i in range(ready):
        _same(same[i % ring], p[i], by_chord, m)
    for j in range(n):                              # beat 0 beside each other one
        for k in range(min(AROUND, n - 1 - j) + 1):
            if k < ready:
                along[j] += same[k, j + k]
    for i in range(n):
        if i + AROUND < n:
            _same(same[(i + AROUND) % ring], p[i + AROUND], by_chord, m)
            if i == 0:
                row = same[AROUND % ring]
                for j in range(n - AROUND):
                    along[j] += row[j + AROUND]
        if i > 0:                                   # one beat on in both: a new pair comes in, the oldest goes
            for j in range(n - 1, 0, -1):
                along[j] = along[j - 1]
            along[0] = 0.0
            for k in range(min(AROUND, n - 1 - i) + 1):
                along[0] += same[(i + k) % ring, k]
            if i + AROUND < n:
                row = same[(i + AROUND) % ring]
                for j in range(1, n - AROUND):
                    along[j] += row[j + AROUND]
            if i - 1 - AROUND >= 0:
                row = same[(i - 1 - AROUND) % ring]
                for j in range(1 + AROUND, n):
                    along[j] -= row[j - 1 - AROUND]
        centre = same[i % ring]
        for j in range(n):
            beats = 1 + min(AROUND, i, j) + min(AROUND, n - 1 - i, n - 1 - j)
            agree[j] = (along[j] - centre[j]) / max(beats - 1, 1) * min(beats / WHOLE, 1.0)
        _add_best(agree, i, logp, out, weight)
    return out, weight


@njit(cache=True, nogil=True)
def _same(row: np.ndarray, own: np.ndarray, by_chord: np.ndarray, m: int) -> None:
    row[:] = 0
    for c in range(m):
        if own[c] > 1e-4:                           # (most chords have next to no chance)
            row += own[c] * by_chord[c]


@njit(cache=True, nogil=True)
def _add_best(agree: np.ndarray, i: int, logp: np.ndarray, out: np.ndarray, weight: np.ndarray) -> None:
    """The highest ridges of beat i: the tops of its agreement, over the mean around each."""
    n = len(agree)
    best, at = np.full(BEST, LEAST), np.full(BEST, -1)
    total, a, b = 0.0, 0, 0                         # of agree[a:b], the rivals of j
    for j in range(n):
        while b < min(j + RIVALS + 1, n):
            total += agree[b]
            b += 1
        while a < j - RIVALS:
            total -= agree[a]
            a += 1
        if abs(i - j) < APART:
            continue
        top = True
        for k in range(max(j - 2, 0), min(j + 3, n)):
            top = top and agree[j] >= agree[k]
        ridge = agree[j] - total / (b - a)
        if top and ridge > best[-1]:
            k = BEST - 1
            while k > 0 and ridge > best[k - 1]:
                best[k], at[k] = best[k - 1], at[k - 1]
                k -= 1
            best[k], at[k] = ridge, j
    for ridge, j in zip(best, at):
        if j >= 0:
            out[i] += ridge * logp[j]
            weight[i] += ridge
    if weight[i] > 0:
        out[i] /= weight[i]
