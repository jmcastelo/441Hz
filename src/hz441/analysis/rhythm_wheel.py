"""A song's rhythm as a picture: its rhythm wheel and its groove signature.

Each beat stores its **groove**, the percussive onsets at `STEPS` places across the beat over their
mean, and its percussive loudness (`Embedding.percussive`, the same in every space). A rhythm wheel
folds the song on a group of `L` beats (4 in most songs), as a metre is felt: angle is the place in the group,
`8 L` steps clockwise, the first centred on twelve o'clock (so a beat's hit is centred on its tick), and each group is a ring, from the centre (the song's start)
to the rim (its end). Step k of beat b is as bright as the drums hit there,

    s_{b,k} = clip(g_{b,k} / q95(g), 0, 1) · ν(ℓ_b),

with g the groove, whose first place is the beat's hit, q95 its 95th percentile and ν the percussive
loudness scaled by its 5th and 95th percentiles, both over the space's audible beats, so the wheels of
a space compare.

The group is the number of beats the rhythm takes to come round (`analysis.pattern`: 3, 4, 5 or 7, or 10
or 14 where the beats go twice as fast as the metre; 4 unless another stands out). At twelve o'clock is the
bar's first beat (`analysis.bars`), which `turn` moves by whole beats; where a bar is cut short, its ring has a
gap and the next begins at twelve o'clock again. The **groove signature** is the mean strength at each of the
`8 L` steps over the song's full groups, with its quartiles. The group, the first beats and the signature are
read from the beats on clear onsets (`Embedding.on_pulse`); the lead-in and the beats of a fade or a held
ending are drawn, not counted. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..embedding.measures import PERCUSSIVE_COLUMNS
from ..features.extract import GROOVE_STEPS
from .bars import Bars, song_bars
from .pattern import Pattern, beat_pattern

STEPS = GROOVE_STEPS            # places across a beat
GROOVE = slice(0, STEPS)        # the groove's columns in `Embedding.percussive`
LOUDNESS = 8 + 12               # the percussive loudness (dB) after the groove and the drums' timbre
LOW_Q, HIGH_Q = 5.0, 95.0
GROUPS = (3, 4, 5, 6, 7, 8, 10, 12, 14, 16)     # the groups a wheel can fold on
RING_IN, RING_OUT = 0.14, 0.94  # the rings' radii, as shares of the wheel's radius
PEAK_OVER = 1.15                # a signature's point: a peak above this many times its mean
MIN_GROUPS = 2                  # full groups needed for a signature and the measures


@dataclass
class RhythmScales:
    """The space's 5th and 95th percentiles of the percussive loudness, and the groove's 95th."""
    loud_low: float
    loud_high: float
    groove_high: float


def rhythm_scales(emb) -> RhythmScales | None:
    """None for a space saved without the percussive measures."""
    perc = getattr(emb, "percussive", None)
    if perc is None or perc.shape[1] < PERCUSSIVE_COLUMNS:
        return None
    audible = ~np.asarray(emb.silent, bool)
    loud = perc[audible, LOUDNESS].astype(np.float64)
    groove = perc[audible][:, GROOVE].astype(np.float64)
    if not len(loud):
        return RhythmScales(0.0, 1.0, 1.0)
    return RhythmScales(float(np.percentile(loud, LOW_Q)), float(np.percentile(loud, HIGH_Q)),
                        float(max(np.percentile(groove, HIGH_Q), 1e-6)))


@dataclass
class Wheel:
    """One song's rhythm wheel, per beat (rings and places from the phase on; strengths 0–1)."""
    track_id: int
    times: np.ndarray           # (n,) the beats' start times (s)
    durations: np.ndarray       # (n,) their durations (s)
    strength: np.ndarray        # (n, STEPS) s_{b,k}
    loudness: np.ndarray        # (n,) the percussive loudness (dB)
    audible: np.ndarray         # (n,) bool
    parts: np.ndarray | None    # (n,) the part's letter (A = 0; −1 none)
    group: int                  # L
    auto_group: bool            # L chosen from the grooves
    phase: int                  # the first beat at twelve o'clock
    turn: int                   # beats the wheel is turned from the bars' first beats
    count: np.ndarray           # (n,) going up: j L + q (`bars.Bars.count`, turned)
    ring: np.ndarray            # (n,) j
    place: np.ndarray           # (n,) q
    rings: int
    tempo: float                # median beats a minute
    steadiness: float           # median correlation of a full group with the mean group (NaN: too few)
    level: float                # the mean strength of the full groups
    points: float               # the signature's points a beat
    signature: np.ndarray       # (8 L,) the mean strength at each step of the group
    low: np.ndarray             # (8 L,) its 25th percentile
    high: np.ndarray            # (8 L,) its 75th percentile
    pattern: Pattern            # the group the rhythm comes round in, and the likeness it is read from
    bars: Bars                  # where its bars start, and how sure that is

    @property
    def sure(self) -> float:
        """How sure half the counted beats' places are, at least (0–1)."""
        s = self.bars.sure[self.bars.sure > 0]
        return float(np.median(s)) if len(s) else 0.0

    def angles(self, b: int, k: int) -> tuple[float, float]:
        """The edges of step k of beat b, radians clockwise from twelve o'clock: a beat's first step is
        centred on the beat's tick."""
        n = STEPS * self.group
        a = STEPS * int(self.place[b]) + k - 0.5
        return 2 * np.pi * a / n, 2 * np.pi * (a + 1) / n

    def edges(self, b: int) -> list[float]:
        """The edges of beat b's cells, in order: from half a step before its tick to half a step before the
        next."""
        return [self.angles(b, k)[0] for k in range(STEPS)] + [self.angles(b, STEPS - 1)[1]]

    def radii(self, j: int) -> tuple[float, float]:
        """Ring j, as shares of the wheel's radius."""
        dr = (RING_OUT - RING_IN) / max(self.rings, 1)
        return RING_IN + j * dr, RING_IN + (j + 1) * dr

    def beat_at(self, angle: float, radius: float) -> int | None:
        """The beat at `angle` (radians clockwise from twelve o'clock) and `radius` (share), or None."""
        if not RING_IN <= radius < RING_OUT or not len(self.times):
            return None
        j = int((radius - RING_IN) / (RING_OUT - RING_IN) * self.rings)
        half = np.pi / (STEPS * self.group)                 # the first step begins half a step early
        q = int(((angle + half) % (2 * np.pi)) / (2 * np.pi) * self.group) % self.group
        hits = np.flatnonzero((self.ring == j) & (self.place == q))
        return int(hits[0]) if len(hits) else None

    def beat_of(self, seconds: float) -> int:
        """The beat playing at `seconds`."""
        return int(np.clip(np.searchsorted(self.times, seconds, side="right") - 1, 0, len(self.times) - 1))

    def beat_under_hand(self, seconds: float) -> int:
        """The beat whose cells the hand is in: the next one from half a step before it starts, since a
        beat's first cell is centred on its tick."""
        b = self.beat_of(seconds)
        late = seconds - self.times[b] >= (1 - 0.5 / STEPS) * float(self.durations[b])
        return min(b + 1, len(self.times) - 1) if late else b

    def hand(self, seconds: float) -> float:
        """The angle of a moment: its beat's place in the group, and how far into the beat it is (on the
        beat's tick as it starts)."""
        b = self.beat_of(seconds)
        frac = np.clip((seconds - self.times[b]) / max(float(self.durations[b]), 1e-6), 0.0, 1.0)
        return 2 * np.pi * (int(self.place[b]) + float(frac)) / self.group


def _strength(perc: np.ndarray, audible: np.ndarray, sc: RhythmScales) -> tuple[np.ndarray, np.ndarray]:
    """(the strengths s, the groove g)."""
    g = perc[:, GROOVE].astype(np.float64)
    loud = np.clip((perc[:, LOUDNESS].astype(np.float64) - sc.loud_low)
                   / max(sc.loud_high - sc.loud_low, 1e-9), 0.0, 1.0)
    s = np.clip(g / sc.groove_high, 0.0, 1.0) * loud[:, None]
    s[~audible] = 0.0
    return s, g


def rhythm_wheel(emb, track_id: int, sc: RhythmScales, group: int | None = None, turn: int = 0) -> Wheel:
    """The song's wheel: `group` beats a ring (None: the one its rhythm comes round in), turned `turn` beats from
    the bars' first beats."""
    sl = emb.rows(track_id)
    perc = np.asarray(emb.percussive[sl])
    audible = ~np.asarray(emb.silent[sl], bool)
    times = np.asarray(emb.times[sl], np.float64)
    durations = np.asarray(emb.durations[sl], np.float64)
    n = len(times)
    s, groove = _strength(perc, audible, sc)
    auto = group not in GROUPS
    pulse = emb.on_pulse(sl)
    counted = audible & pulse
    pattern = beat_pattern(groove, counted)
    L = pattern.group if auto else int(group)
    bars = song_bars(emb, track_id, L)
    count = bars.count - int(turn) % L
    if n:
        count -= count[0] // L * L              # the beats before the first full group make a partial ring
    ring, place = count // L, count % L
    rings = int(ring.max()) + 1 if n else 0
    firsts = np.flatnonzero(place == 0)
    p = int(firsts[0]) if len(firsts) else 0
    firsts = firsts[firsts + L <= n]                                    # full groups: every place, on the pulse
    firsts = firsts[count[firsts + L - 1] - count[firsts] == L - 1]
    rows = firsts[:, None] + np.arange(L)
    G = s[rows[pulse[rows].all(axis=1)]].reshape(-1, L * STEPS)
    full = len(G)
    if full >= MIN_GROUPS:
        sig, low, high = G.mean(axis=0), np.percentile(G, 25, axis=0), np.percentile(G, 75, axis=0)
        live = G.std(axis=1) > 1e-9
        if sig.std() > 1e-9 and live.any():
            c = [np.corrcoef(x, sig)[0, 1] for x in G[live]]
            steadiness = float(np.median(c))
        else:
            steadiness = np.nan
        level = float(sig.mean())
        N = len(sig)
        peaks = [i for i in range(N) if sig[i] > sig[i - 1] and sig[i] >= sig[(i + 1) % N]
                 and sig[i] > PEAK_OVER * sig.mean()]
        points = len(peaks) / L
    else:
        sig = low = high = np.zeros(L * STEPS)
        steadiness, level, points = np.nan, float(s[audible].mean()) if audible.any() else 0.0, 0.0
    d = durations[counted & (durations > 0)]
    tempo = float(60.0 / np.median(d)) if len(d) else 0.0
    parts = np.asarray(emb.parts[sl]) if getattr(emb, "parts", None) is not None else None
    return Wheel(track_id=int(track_id), times=times, durations=durations, strength=s,
                 loudness=perc[:, LOUDNESS].astype(np.float64), audible=audible, parts=parts, group=L,
                 auto_group=auto, phase=p, turn=int(turn) % L, count=count, ring=ring, place=place, rings=rings,
                 tempo=tempo, steadiness=steadiness, level=level, points=points,
                 signature=sig, low=low, high=high, pattern=pattern, bars=bars)
