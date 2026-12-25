"""A song as a picture: its portrait, seven measures in their own visual channels round a circle.

Time runs clockwise round the circle from twelve o'clock, one turn the whole song; beat b is a wedge
from angle θ_b = 2π (t_b − t₀) / T to θ'_b = 2π (t_b + d_b − t₀) / T. Each channel shows one measure,
mapped as it is perceived:

- the wedge's distance from the centre is the **register** (higher notes farther out);
- its thickness is the **loudness**;
- its hue is the beat's **place on the circle of fifths** (C = 0, red, then G, D, … round the colour
  wheel: neighbouring keys, which share six notes, get neighbouring colours);
- its saturation is the **clarity** of that key (drums, noise and chromatic passages fade to grey);
- its lightness is the **brightness**;
- the song's **parts** (A B A …) are arcs on the rim, and their **phrases** thinner arcs inside them;
- its **repeats** (passages that come back, from its recurrence plot) are chords through the centre.

Every measure is scaled by the 5th and 95th percentiles of the space's audible beats (`scales`), so
that the portraits of a space compare: a quiet song looks quiet next to a loud one. *Hairy* portraits
take each beat as it is; *smooth* ones the running median of the register over `SMOOTH_REGISTER`
beats and the running mean of the loudness over `SMOOTH_LOUDNESS`. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from . import keys as K
from . import recurrence as R

SCALED = ("loudness", "brightness", "register")
LOW_Q, HIGH_Q = 5.0, 95.0      # the percentiles a measure is scaled between
OUTER = 0.94                    # the ribbon's farthest edge, as a share of the portrait's radius (inside the rim)
HALF_MAX = 0.13                 # half the ribbon's thickness at full loudness, as a share of the radius
RADIUS_IN = 0.30                # the ribbon's centre line at the lowest register, as a share of the radius …
RADIUS_SPAN = OUTER - HALF_MAX - RADIUS_IN   # … and its rise to the highest (0.51): loud high beats end at OUTER
HALF_MIN = 0.08                 # … at the quietest, as a share of HALF_MAX
SATURATION = (0.12, 0.83)       # saturation = a + b · clarity
LIGHTNESS = (0.28, 0.50)        # lightness = a + b · brightness
SMOOTH_REGISTER = 8             # beats in a smooth portrait's running median of the register
SMOOTH_LOUDNESS = 4             # … and in its running mean of the loudness
CHORD_BEATS = 8                 # the shortest repeat drawn as a chord
MAX_CHORDS = 40                 # the longest this many are drawn


@dataclass
class Scales:
    """The 5th and 95th percentiles of each scaled measure over a space's audible beats."""
    low: dict[str, float]
    high: dict[str, float]

    def unit(self, name: str, values: np.ndarray) -> np.ndarray:
        """`values` scaled to 0–1 (clipped); NaN stays NaN."""
        lo, hi = self.low[name], self.high[name]
        return np.clip((np.asarray(values, np.float64) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def scales(emb) -> Scales:
    audible = ~np.asarray(emb.silent, bool)
    low, high = {}, {}
    for name in SCALED:
        v = emb.scalar(name)[audible]
        v = v[np.isfinite(v)]
        low[name], high[name] = ((float(np.percentile(v, LOW_Q)), float(np.percentile(v, HIGH_Q)))
                                 if len(v) else (0.0, 1.0))
    return Scales(low, high)


@dataclass
class Turn:
    """A song's beats once round a circle, each a wedge (angles in radians, clockwise from twelve o'clock; radii and half
    thicknesses as shares of the picture's radius)."""
    track_id: int
    times: np.ndarray           # (n,) the beats' start times (s)
    start: np.ndarray           # (n,) θ_b
    end: np.ndarray             # (n,) θ'_b
    duration: float             # T
    radius: np.ndarray          # (n,) the wedge's centre
    half: np.ndarray            # (n,) half its thickness
    audible: np.ndarray         # (n,) bool: drawn

    def angle(self, seconds: float) -> float:
        """The angle of a moment of the song."""
        return 2 * np.pi * (seconds - self.times[0]) / self.duration if self.duration > 0 else 0.0

    def beat_at(self, angle: float) -> int:
        """The beat whose wedge holds `angle` (radians, clockwise from twelve o'clock)."""
        a = angle % (2 * np.pi)
        return int(np.clip(np.searchsorted(self.start, a, side="right") - 1, 0, len(self.start) - 1))


@dataclass
class Portrait(Turn):
    """One song's portrait, per beat (colours as HSL in 0–1)."""
    hue: np.ndarray             # (n,)
    saturation: np.ndarray      # (n,)
    lightness: np.ndarray       # (n,)
    places: np.ndarray          # (n,) int: the place on the circle of fifths
    clarity: np.ndarray         # (n,) its clarity, 0–1
    values: dict[str, np.ndarray]   # (n,) the raw loudness (dB), brightness (log₂ Hz), register (MIDI)
    parts: list[tuple[int, int, int]]   # (first beat, end beat, letter: A = 0) of each part
    phrases: list[tuple[int, int, int]]     # (first beat, end beat, its part's place in `parts`) of each phrase


def angles(times: np.ndarray, durations: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """θ_b, θ'_b and T of a song's beats."""
    if not len(times) or not (total := float(times[-1] + durations[-1] - times[0])) > 0:
        return np.zeros(len(times)), np.zeros(len(times)), 0.0
    return 2 * np.pi * (times - times[0]) / total, 2 * np.pi * (times + durations - times[0]) / total, total


def song_portrait(emb, track_id: int, sc: Scales, smooth: bool = False) -> Portrait:
    sl = emb.rows(track_id)
    t = np.asarray(emb.times[sl], np.float64)
    d = np.asarray(emb.durations[sl], np.float64)
    n = len(t)
    start, end, total = angles(t, d)
    loud_raw, bright_raw, reg_raw = (np.asarray(emb.scalar(m)[sl], np.float64) for m in SCALED)
    audible = ~np.asarray(emb.silent[sl], bool)
    reg = sc.unit("register", reg_raw)
    reg = np.where(np.isfinite(reg), reg, 0.5)              # no notes: the middle
    loud = sc.unit("loudness", loud_raw)
    loud = np.where(np.isfinite(loud), loud, 0.0)
    if smooth and n:
        reg = median_filter(reg, size=SMOOTH_REGISTER, mode="nearest")
        loud = uniform_filter1d(loud, SMOOTH_LOUDNESS, mode="nearest")
    bright = sc.unit("brightness", bright_raw)
    bright = np.where(np.isfinite(bright), bright, 0.5)
    if emb.pitch_classes is not None and n:
        places, clarity = K.key_track(emb.pitch_classes[sl], np.array([0, n]), emb.silent[sl])
    else:
        places, clarity = np.zeros(n, np.int8), np.zeros(n, np.float32)
    parts = []
    if emb.parts is not None and n:
        lab = np.asarray(emb.parts[sl])
        firsts = np.r_[0, np.flatnonzero(np.diff(lab)) + 1]
        ends = np.r_[firsts[1:], n]
        parts = [(int(a), int(b), int(lab[a])) for a, b in zip(firsts, ends) if lab[a] >= 0]
    phrases = []
    if parts and getattr(emb, "phrases", None) is not None:
        firsts = np.r_[0, np.flatnonzero(np.diff(np.asarray(emb.phrases[sl]))) + 1]
        within = np.searchsorted([a for a, _, _ in parts], firsts, side="right") - 1
        phrases = [(int(a), int(b), int(k)) for a, b, k in zip(firsts, np.r_[firsts[1:], n], within)]
    return Portrait(
        track_id=int(track_id), times=t, start=start, end=end,
        radius=RADIUS_IN + RADIUS_SPAN * reg,
        half=HALF_MAX * (HALF_MIN + (1 - HALF_MIN) * loud),
        hue=(places.astype(np.float64) % K.PLACES) / K.PLACES,
        saturation=SATURATION[0] + SATURATION[1] * clarity,
        lightness=LIGHTNESS[0] + LIGHTNESS[1] * bright,
        audible=audible, places=places.astype(int), clarity=clarity.astype(np.float64),
        values={"loudness": loud_raw, "brightness": bright_raw, "register": reg_raw},
        parts=parts, phrases=phrases, duration=total)


@dataclass
class Chord:
    """A passage and its return: beats `first`… and `second`… of the song, `beats` long."""
    first: int
    second: int
    beats: int


@dataclass
class ChordBand:
    """Chords merged where they overlap: beats `a0`…`a1` − 1 of the song return as `b0`…`b1` − 1."""
    a0: int
    a1: int
    b0: int
    b1: int

    @property
    def beats(self) -> int:
        return max(self.a1 - self.a0, self.b1 - self.b0)


def merge_chords(chords: list[Chord]) -> list[ChordBand]:
    """The chords as bands, those whose passages both overlap merged into one (the union of their
    first passages and of their returns), until no two bands overlap so; longest first. REP's loop
    points give many overlapping runs of one repeat, which would otherwise be drawn on top of each
    other. A merged passage that would reach into its return is cut where the return starts."""
    bands = [[c.first, c.first + c.beats, c.second, c.second + c.beats] for c in chords]
    merged = True
    while merged:
        merged = False
        out: list[list[int]] = []
        for s in sorted(bands):
            for m in out:
                if s[0] < m[1] and m[0] < s[1] and s[2] < m[3] and m[2] < s[3]:
                    m[:] = [min(m[0], s[0]), max(m[1], s[1]), min(m[2], s[2]), max(m[3], s[3])]
                    merged = True
                    break
            else:
                out.append(list(s))
        bands = out
    result = [ChordBand(a0, min(a1, b0), b0, b1) for a0, a1, b0, b1 in bands if min(a1, b0) > a0]
    return sorted(result, key=lambda b: (-b.beats, b.a0))


def repeat_chords(emb, track_id: int, min_beats: int = CHORD_BEATS, most: int = MAX_CHORDS,
                  rec: R.Recurrence | None = None) -> list[Chord]:
    """The song's repeats of at least `min_beats` beats, longest first (at most `most`): the runs of
    its recurrence plot's loop points (diagonal lines off the blocks, as REP counts them), each
    counted only up to its lag, as for the longest return. Beats are counted within the song. `rec`:
    the song's recurrence, when already worked out (`recurrence.song_rqa`)."""
    sl = emb.rows(track_id)
    if rec is None:
        rec = R.song_rqa(emb, int(track_id))
    if rec is None:
        return []
    r = rec.matrix
    diag, blocks, _ = R._lines(r, R.LMIN)
    loops = (diag >= R.LMIN) & ~blocks
    if not loops.any():
        return []
    runs = R._run_lengths(loops)
    top = np.zeros_like(runs)
    top[1:] = runs[:-1]
    first = (runs > 0) & (top == 0)
    lag = np.arange(len(r))[None, :]
    counted = np.where(first, np.minimum(runs, lag), 0)
    ii, kk = np.nonzero(counted >= min_beats)
    lengths = counted[ii, kk]
    order = np.argsort(-lengths, kind="stable")[:most]
    rows = rec.rows
    return [Chord(first=int(rows[ii[o]] - sl.start), second=int(rows[ii[o] + kk[o]] - sl.start),
                  beats=int(lengths[o])) for o in order]
