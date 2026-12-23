"""Where the bars start (M39): each beat's place in its group, and how sure it is.

`analysis.pattern` says how many beats a group has; this says which of them is the first. No single clue
does: the kick marks beat 1 in many songs and not in others, and chords change there more often than not. So
ten **clues** (`CLUES`) are read at every beat from what a space stores: the drums (the hit, the off-beat, the
percussive loudness), the steps in loudness and brightness, the changes of harmony and of the drums' timbre.
(A new part of the form is not one: the parts are found from the bars, `analysis.structure`.) Each is standardised over the song's counted beats, x = clip((v − median) / sd, ±4),
and weighed at the beat and its `CONTEXT` neighbours on each side into the **evidence** that the beat is a
first one, in log-odds:

    z_b = w_0 + Σ_c Σ_{|k| ≤ CONTEXT} w_{c,k} x_{c, b+k}

The `WEIGHTS` are a logistic regression fitted once to 20 Beatles songs with published bar annotations (New
ideas §12.5.5), damped so that the sureness below is honest.

One beat's evidence is weak; a song's adds up, because first beats come every L beats. The place q_b goes
round 0, 1 … L − 1, and with a small chance `SLIP` starts anywhere: an odd bar, or a beat the tracker missed
or added. The probability of each place given the whole song (forward–backward) gives the place, the likeliest,
and its probability is how **sure** it is.

The places are kept as a **count**, a running number whose remainder by L is the place: it goes up by one a
beat, and by more where a bar is cut short. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..embedding.measures import SCALARS
from .pattern import beat_pattern

CONTEXT = 2             # beats on each side whose clues count
SLIP = 2e-3             # the chance that the count starts anew at a beat
LIMIT = 4.0             # a clue's standardised value is clipped to ±this
SURE = 0.9              # a song's bars are found when half its counted beats are at least this sure
GROOVE = slice(0, 8)    # the columns of `Embedding.percussive`: the groove,
TIMBRE = slice(8, 20)   # the drums' timbre and their loudness
LOUDNESS = 20

CLUES = ("hit", "off-beat", "drum loudness", "hit × loudness", "loudness step", "brightness step",
         "harmony, 1 beat", "harmony, 2 beats", "harmony, 4 beats", "drum timbre")
BIAS = -0.631
WEIGHTS = np.array([        # rows: the beat two before … two after; columns: `CLUES`
    [-0.057, 0.004, 0.004, -0.062, -0.001, -0.102, -0.035, -0.082, -0.050, -0.017],
    [-0.027, -0.041, 0.021, 0.064, -0.034, 0.052, -0.029, -0.030, 0.005, -0.076],
    [0.045, -0.006, 0.031, -0.011, 0.122, -0.014, 0.186, 0.144, 0.115, 0.131],
    [0.083, 0.017, -0.055, 0.034, -0.086, 0.043, -0.119, -0.061, -0.176, -0.035],
    [-0.097, -0.006, 0.018, -0.059, 0.014, -0.093, -0.012, -0.090, 0.038, -0.024],
])


@dataclass
class Bars:
    group: int                  # L, beats a bar
    count: np.ndarray           # (n,) int, going up: its remainder by L is the beat's place in the bar
    sure: np.ndarray            # (n,) the probability of that place (0: a beat not counted)
    found: bool                 # half the counted beats are at least `SURE`

    @property
    def place(self) -> np.ndarray:
        """(n,) 0 for a bar's first beat."""
        return self.count % self.group


def change(x: np.ndarray, k: int) -> np.ndarray:
    """How different the k beats from each beat on are from the k before it: 1 − the cosine of their sums."""
    n = len(x)
    total = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    i = np.arange(n)
    after = total[np.minimum(i + k, n)] - total[i]
    before = total[i] - total[np.maximum(i - k, 0)]
    d = 1 - (after * before).sum(axis=1) / (np.linalg.norm(after, axis=1) * np.linalg.norm(before, axis=1) + 1e-9)
    d[:1] = 0.0
    return d


def clues(emb, sl: slice, counted: np.ndarray) -> np.ndarray:
    """(n, clues) of a song's beats, standardised over the `counted` ones; 0 for what the space lacks."""
    n = sl.stop - sl.start
    perc = np.nan_to_num(np.asarray(emb.percussive[sl], np.float64))
    drums = perc[:, LOUDNESS]
    timbre = perc[:, TIMBRE]
    timbre = (timbre - timbre.mean(axis=0)) / (timbre.std(axis=0) + 1e-6)
    none = np.zeros(n)

    def step(name: str) -> np.ndarray:
        if getattr(emb, "scalars", None) is None:
            return none
        v = np.nan_to_num(np.asarray(emb.scalars[sl, SCALARS.index(name)], np.float64))
        return np.diff(v, prepend=v[:1])

    classes = getattr(emb, "pitch_classes", None)
    harmony = [none] * 3 if classes is None else \
        [change(np.asarray(classes[sl], np.float64), k) for k in (1, 2, 4)]
    x = np.column_stack([perc[:, 0], perc[:, 4], drums, perc[:, 0] * 10 ** (drums / 20), step("loudness"),
                         step("brightness"), *harmony, change(timbre, 1)])
    if not counted.any():
        return np.zeros_like(x)
    x = (x - np.median(x[counted], axis=0)) / (x[counted].std(axis=0) + 1e-6)
    return np.clip(np.nan_to_num(x), -LIMIT, LIMIT)


def around(x: np.ndarray) -> np.ndarray:
    """(n, 2 CONTEXT + 1, clues): each beat's clues and its neighbours', 0 beyond the ends."""
    n = len(x)
    p = np.pad(x, ((CONTEXT, CONTEXT), (0, 0)))
    return np.stack([p[k:k + n] for k in range(2 * CONTEXT + 1)], axis=1)


def evidence(x: np.ndarray) -> np.ndarray:
    """(n,) log-odds that each beat is a first one."""
    return BIAS + np.tensordot(around(x), WEIGHTS, axes=2)


@njit(cache=True)
def _around_the_bar(yes: np.ndarray, no: np.ndarray, group: int, slip: float) -> np.ndarray:
    """Forward–backward over the places of a bar: (n, group) probabilities, from each beat's likelihood as a
    first beat (`yes`) and as another (`no`)."""
    n = len(yes)
    ahead, back = np.empty((n, group)), np.ones((n, group))
    stay, anew = 1.0 - slip, slip / group
    for b in range(n):
        for q in range(group):
            come = 1.0 if b == 0 else stay * ahead[b - 1, (q - 1) % group] + anew
            ahead[b, q] = come * (yes[b] if q == 0 else no[b])
        ahead[b] /= ahead[b].sum()
    for b in range(n - 2, -1, -1):
        total = 0.0
        for q in range(group):
            total += back[b + 1, q] * (yes[b + 1] if q == 0 else no[b + 1])
        for q in range(group):
            to = (q + 1) % group
            back[b, q] = stay * back[b + 1, to] * (yes[b + 1] if to == 0 else no[b + 1]) + anew * total
        back[b] /= back[b].sum()
    p = ahead * back
    for b in range(n):
        p[b] /= p[b].sum()
    return p


def places(z: np.ndarray, group: int) -> np.ndarray:
    """(n, group): the probability of each place at each beat, given the evidence `z` of the whole song."""
    return _around_the_bar(np.exp(-np.logaddexp(0.0, -z)), np.exp(-np.logaddexp(0.0, z)), int(group), SLIP)


def as_count(place: np.ndarray, group: int) -> np.ndarray:
    """The running number whose remainder by `group` is `place`: up by one, or by more over the places a bar
    skips."""
    if not len(place):
        return np.zeros(0, np.int64)
    skip = (np.diff(place) - 1) % group
    return int(place[0]) + np.concatenate([[0], np.cumsum(1 + skip)]).astype(np.int64)


def song_bars(emb, track_id: int, group: int) -> Bars:
    """A song's bars of `group` beats. The lead-in and the beats of a fade or a held ending
    (`Embedding.on_pulse`) are counted on from the others."""
    sl = emb.rows(track_id)
    pulse = np.asarray(emb.on_pulse(sl), bool)
    n, at = len(pulse), np.flatnonzero(pulse)
    sure = np.zeros(n)
    if not len(at):
        return Bars(group, np.arange(n), sure, False)
    a, e = int(at[0]), int(at[-1]) + 1
    p = places(evidence(clues(emb, sl, pulse))[a:e], group)
    sure[a:e] = p.max(axis=1)
    place = np.zeros(n, np.int64)
    place[a:e] = p.argmax(axis=1)
    place[:a] = (place[a] - np.arange(a, 0, -1)) % group
    place[e:] = (place[e - 1] + 1 + np.arange(n - e)) % group
    return Bars(group, as_count(place, group), sure, bool(np.median(sure[a:e]) >= SURE))


def own_bars(emb, track_id: int) -> Bars:
    """A song's bars, of the beats its rhythm takes to come round (`analysis.pattern`)."""
    sl = emb.rows(track_id)
    counted = ~np.asarray(emb.silent[sl], bool) & np.asarray(emb.on_pulse(sl), bool)
    return song_bars(emb, track_id, beat_pattern(emb.percussive[sl][:, GROOVE], counted).group)


def space_bars(emb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of every beat of a space: its place in its bar, the beats of that bar (the song's group,
    `analysis.pattern`) and how sure the place is."""
    n = len(emb.times)
    place, group, sure = np.zeros(n, np.int64), np.ones(n, np.int64), np.zeros(n)
    for tid in emb.track_ids:
        sl = emb.rows(int(tid))
        b = own_bars(emb, int(tid))
        place[sl], group[sl], sure[sl] = b.place, b.group, b.sure
    return place, group, sure


def broken(place: np.ndarray, group: np.ndarray, sure: np.ndarray, q: int, c: np.ndarray) -> np.ndarray:
    """0–1 for each beat `c` played after beat `q`: how surely it breaks the bar. The beat due is the one after
    q's; where the bars differ in length, only a first beat after a whole bar is."""
    nxt = (place[q] + 1) % group[q]
    kept = (place[c] == nxt) & ((group[c] == group[q]) | (nxt == 0))
    return np.where(kept, 0.0, sure[q] * sure[c])
