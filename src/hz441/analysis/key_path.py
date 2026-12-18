"""A song's harmony as a line: its key path inside the circle of fifths.

Each pitch class c sits at its place on the circle of fifths, 7c mod 12 steps from C. The seven notes
of a major key, F to B for C major, centre two steps clockwise of its tonic (on D), so each place is
turned back by two steps, φ_c = 2π ((7c mod 12) − 2) / 12, and the pitch-class shares s̄_{b,c},
averaged over `smooth` beats around beat b (silent beats count as none), give the point

    z_b = Σ_c s̄_{b,c} e^{i φ_c} / Σ_c s̄_{b,c},

whose angle (clockwise from twelve o'clock, C there, as the portrait's hues) is the key's place, a
major key and its relative minor alike, and whose distance from the centre is how much the notes
gather round it: a single note at 1, the seven notes of a key sounding equally at `DIATONIC` (0.53),
all twelve at 0. It is drawn at min(|z_b| / `REACH`, 1) of the picture's radius. Over 8 beats
(*Chords*) the point lies within one step of the key track in about three beats of four; over 32
(*Sections*) it follows the key at a section's scale.

Three measures of the path: its **focus**, the median of |z_b| over the beats with notes; its
**spread**, the root mean square distance of its points from their mean; and its **wandering**, its
length a minute. No Qt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

PLACES = 12
TURN_BACK = 2                   # steps from a major scale's centre back to its tonic
SMOOTHING = {"chords": 8, "sections": 32}
REACH = 0.7                     # |z| drawn at the rim
DIATONIC = float(abs(np.exp(1j * np.pi / 6 * np.arange(-3, 4)).sum()) / 7)   # 0.533
ANGLES = 2 * np.pi * (((7 * np.arange(PLACES)) % PLACES) - TURN_BACK) / PLACES  # φ_c


@dataclass
class KeyPath:
    """One song's key path, per beat (`valid`: the beat has notes around it and is audible)."""
    track_id: int
    times: np.ndarray           # (n,) the beats' start times (s)
    durations: np.ndarray       # (n,)
    z: np.ndarray               # (n,) complex z_b (0 where not valid)
    valid: np.ndarray           # (n,) bool
    parts: np.ndarray | None    # (n,) the part's letter (A = 0; −1 none)
    smooth: int                 # beats averaged
    focus: float                # median |z| (NaN: no notes)
    spread: float               # rms distance from the mean point
    wandering: float            # the path's length a minute

    def radius(self) -> np.ndarray:
        """(n,) each point's distance from the centre, as a share of the picture's radius."""
        return np.minimum(np.abs(self.z) / REACH, 1.0)

    def xy(self) -> np.ndarray:
        """(n, 2) each point as shares of the radius, x to the right and y downwards (screen)."""
        r, a = self.radius(), np.angle(self.z)
        return np.column_stack([r * np.sin(a), -r * np.cos(a)])

    def places(self) -> np.ndarray:
        """(n,) the place each point points at (0 = C, 1 = G, …)."""
        return np.round(np.angle(self.z) / (2 * np.pi / PLACES)).astype(np.int64) % PLACES

    def beat_near(self, x: float, y: float, within: float = 0.05) -> int | None:
        """The beat whose point is nearest (x, y) (shares of the radius, as `xy`), if within `within`."""
        idx = np.flatnonzero(self.valid)
        if not len(idx):
            return None
        d = np.hypot(*(self.xy()[idx] - (x, y)).T)
        i = int(np.argmin(d))
        return int(idx[i]) if d[i] <= within else None

    def beat_of(self, seconds: float) -> int:
        return int(np.clip(np.searchsorted(self.times, seconds, side="right") - 1, 0, len(self.times) - 1))


def points(pitch_classes: np.ndarray, silent: np.ndarray, smooth: int) -> tuple[np.ndarray, np.ndarray]:
    """(z_b, valid) for one song's beats."""
    p = np.array(pitch_classes, dtype=np.float64)
    p[np.asarray(silent, bool)] = 0.0
    z = p @ np.exp(1j * ANGLES)
    total = p.sum(axis=1)
    if smooth > 1 and len(p):
        z = uniform_filter1d(z.real, smooth, mode="nearest") + 1j * uniform_filter1d(z.imag, smooth, mode="nearest")
        total = uniform_filter1d(total, smooth, mode="nearest")
    valid = (total > 1e-9) & ~np.asarray(silent, bool)
    return np.where(valid, z / np.maximum(total, 1e-12), 0.0), valid


def key_path(emb, track_id: int, smooth: int = SMOOTHING["chords"]) -> KeyPath:
    sl = emb.rows(track_id)
    times = np.asarray(emb.times[sl], np.float64)
    durations = np.asarray(emb.durations[sl], np.float64)
    n = len(times)
    if getattr(emb, "pitch_classes", None) is None or not n:
        z, valid = np.zeros(n, complex), np.zeros(n, bool)
    else:
        z, valid = points(emb.pitch_classes[sl], emb.silent[sl], int(smooth))
    parts = np.asarray(emb.parts[sl]) if getattr(emb, "parts", None) is not None else None
    v = z[valid]
    if len(v):
        focus = float(np.median(np.abs(v)))
        spread = float(np.sqrt(np.mean(np.abs(v - v.mean()) ** 2)))
        minutes = float(times[-1] + durations[-1] - times[0]) / 60.0
        steps = np.abs(np.diff(z))[valid[1:] & valid[:-1]]
        wandering = float(steps.sum() / minutes) if minutes > 0 else 0.0
    else:
        focus = spread = wandering = float("nan")
    return KeyPath(track_id=int(track_id), times=times, durations=durations, z=z, valid=valid, parts=parts,
                   smooth=int(smooth), focus=focus, spread=spread, wandering=wandering)
