"""What the Meters panel reads at the playing instant, and how it scales it.

All values come from the per-frame analysis of the playing song (`features.frames`), so they are the
same measures, in the same units, as everywhere else in the program:

- the scalar measures (`SCALARS`), each placed as a *percentile of the selection* (from the per-beat values
  stored with the space: 50 % = typical), with the real value for the scale;
- the mel spectrum (64 bands, dB on a fixed absolute scale, so songs compare);
- the chroma (12 pitch classes, 0–1 per frame);
- pitch over octaves (84 semitones, C1–B7): energy and notes, each scaled 0–1 for the song (energy
  over the top `PITCH_RANGE_DB` dB, notes through a square root), with the register and the lowest
  strong note (the bass);
- the bass (12 pitch classes: the notes below C3 folded, as shares of all the notes), scaled so that
  `BASS_FULL` of the notes in one pitch class is full;
- the timbre of the whole sound and of its percussive part, as the spectral outline their MFCCs
  encode (`timbre_envelope`: the inverse DCT without the level, in dB about the frame's mean level
  per mel band), on a fixed scale of ±`TIMBRE_DB`;
- the modulation spectrum (6 bands × 5 rates, log10 power), on the fixed scale `MOD_RANGE`;
- the groove of the last group of beats, filled in as the playhead passes each place
  (`groove_targets`, from the song's rhythm wheel: per beat, as stored with the space);
- the coordinates in a space (its fitted model applied to the frames), in units of the selection's
  spread along each component (0 = the selection's average sound).

The fixed scales were set on the reference library (85 742 audible beats): the timbre outline's 1st
and 99th percentiles are −39 and +39 dB (the percussive part's −36 and +35), the strongest bass pitch
class a median 20 % of the notes and 52 % at the 95th percentile, the modulation cells' 5th and 99th
percentiles −3.0 and −0.4.

`Ballistics` gives values a meter's motion: fast rise, slow fall, and peak-hold marks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import idct

from ..embedding.measures import MEASURES, SCALARS, measure_values, space_matrix
from ..embedding.model import Embedding
from ..features.frames import FrameFeatures
from ..features.pitch import MIDI_LOW, has_notes, note_name

SPECTRUM_DB = (-60.0, 30.0)     # analyser scale: power in dB, absolute reference (as stored)
WINDOW = 0.06                   # seconds of frames averaged at each reading
PITCH_RANGE_DB = 36.0           # energy per semitone: the song's loudest semitones down to this many dB below
BASS_LEVEL = 0.3                # the bass is the lowest note at least this share of the strongest (scaled) note
BASS_FULL = 0.6                 # the bass meter: this share of the notes in one pitch class is full
TIMBRE_DB = 40.0                # the timbre meters: ± this many dB about the frame's mean level
MOD_RANGE = (-3.0, -0.4)        # the modulation meter: log10 power from this (empty) to this (full)
CHORD_LEVEL = 0.5               # the chromatic circle's chord: pitch classes at least this share of the strongest
# Circle of fifths, as pitch-class numbers (C = 0).
FIFTHS = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]


def format_value(name: str, v: float) -> str:
    """A scalar measure's value in its natural unit."""
    if not np.isfinite(v):
        return "–"
    if name == "loudness":
        return f"{v:.0f} dB"
    if name == "brightness":
        return f"{2 ** v:.0f} Hz"
    if name == "noisiness":
        return f"{10 ** v:.2g}" if 10 ** v < 0.01 else f"{10 ** v:.3f}"
    if name == "loudness_var":
        return f"±{v:.1f} dB"
    if name == "brightness_var":
        return f"±{v:.2f} oct"
    if name == "register":
        return note_name(v)
    if name == "pitch_spread":
        return f"±{v:.0f} st"
    if name == "mod_depth":
        return f"{100 * 10 ** v:.0f} %"
    if name == "mod_rate":
        return f"{2 ** v:.1f} Hz"
    return f"{v:.2f}"


def short_label(name: str) -> str:
    return MEASURES[name].label.split(" (")[0]


class LibraryScale:
    """Percentiles of the scalar measures, and the spread of each component, over a space's
    non-silent segments (the selection the space was fitted on)."""

    def __init__(self, emb: Embedding):
        self.name = emb.name
        keep = ~emb.silent
        self.sorted: dict[str, np.ndarray] = {}
        if emb.scalars is not None:
            for j, name in enumerate(SCALARS):
                v = emb.scalars[keep, j]
                self.sorted[name] = np.sort(v[np.isfinite(v)])
        coords = emb.coords[keep] if keep.any() else emb.coords
        self.mean = coords.mean(axis=0) if len(coords) else np.zeros(emb.coords.shape[1])
        self.spread = np.maximum(coords.std(axis=0), 1e-9) if len(coords) else np.ones(emb.coords.shape[1])

    def percentile(self, name: str, v: np.ndarray | float) -> np.ndarray:
        """0..1: share of the selection's segments below `v` (NaN if unknown)."""
        s = self.sorted.get(name)
        v = np.asarray(v, dtype=float)
        if s is None or not len(s):
            return np.full(v.shape, np.nan)
        return np.searchsorted(s, v, side="right") / len(s)

    def value_at(self, name: str, p: float) -> float:
        """The value at percentile p (0..1)."""
        s = self.sorted.get(name)
        if s is None or not len(s):
            return float("nan")
        return float(s[int(np.clip(round(p * (len(s) - 1)), 0, len(s) - 1))])

    def standardise(self, coords: np.ndarray) -> np.ndarray:
        """Coordinates in units of the selection's spread, from its average."""
        k = min(coords.shape[-1], len(self.spread))
        return (coords[..., :k] - self.mean[:k]) / self.spread[:k]


@dataclass
class Reading:
    scalars: np.ndarray       # (len(SCALARS),) values in their units (SCALARS order)
    spectrum: np.ndarray      # (n_mels,) dB
    chroma: np.ndarray        # (12,) 0..1
    coords: np.ndarray | None  # (k,) raw coordinates in the space, or None
    energy: np.ndarray | None = None   # (84,) energy per semitone C1–B7, 0..1 for the song
    notes: np.ndarray | None = None    # (84,) note estimates C1–B7, 0..1 for the song
    register: float = float("nan")    # mean pitch of the notes (MIDI)
    bass: int = -1                     # lowest strong note (MIDI), -1 if none
    bass_classes: np.ndarray | None = None   # (12,) the bass's pitch classes, shares of all the notes
    timbre: np.ndarray | None = None         # (n_mels,) the sound's spectral outline, dB about its mean
    perc_timbre: np.ndarray | None = None    # (n_mels,) the percussive part's
    modulation: np.ndarray | None = None     # (30,) log10 power, 6 bands × 5 rates


class SongMeters:
    """One song's per-frame values, read at any instant."""

    def __init__(self, frames: FrameFeatures, model=None):
        self.frames = frames
        self.scalars = np.column_stack([measure_values(frames, s)[:, 0] for s in SCALARS])
        self.spectrum = frames["mel"]
        self.chroma = frames["chroma"]
        self.energy = self.notes = None
        self.register = np.full(frames.n_frames, np.nan, np.float32)
        if "notes" in frames.groups:
            song = frames.song                      # the whole song's tops and level (an excerpt's too)
            db = frames["pitch"]
            top = song.get("pitch_top", float(np.percentile(db, 99.5)))
            self.energy = np.clip((db - (top - PITCH_RANGE_DB)) / PITCH_RANGE_DB, 0, 1).astype(np.float32)
            n = np.sqrt(np.maximum(frames["notes"], 0))
            n_top = song.get("notes_top", float(np.percentile(n, 99.5)))
            self.notes = np.clip(n / max(n_top, 1e-9), 0, 1).astype(np.float32)
            self.register = measure_values(frames, "register")[:, 0]
            self._has_notes = has_notes(frames["notes"], song.get("notes_level"))
        n_mels = frames["mel"].shape[1]
        self.bass_classes = measure_values(frames, "bass") if "notes" in frames.groups else None
        self.timbre = timbre_envelope(frames["mfcc"], n_mels) if "mfcc" in frames.groups else None
        self.perc_timbre = timbre_envelope(frames["p_mfcc"], n_mels) if "p_mfcc" in frames.groups else None
        self.modulation = frames["modulation"] if "modulation" in frames.groups else None
        self.coords = None
        if model is not None:
            x = np.nan_to_num(space_matrix(frames, model.measures))
            self.coords = model.transform(x).astype(np.float32)

    def _span(self, t: float, window: float) -> slice:
        rate, n = self.frames.frame_rate, self.frames.n_frames
        end = int(np.clip(np.floor((t - self.frames.start) * rate) + 1, 1, n))
        start = max(0, min(end - 1, end - int(round(window * rate))))
        return slice(start, end)

    def at(self, t: float, window: float = WINDOW) -> Reading:
        sl = self._span(t, window)
        return Reading(scalars=self.scalars[sl].mean(axis=0),
                       spectrum=self.spectrum[sl].mean(axis=0),
                       chroma=self.chroma[sl].mean(axis=0),
                       coords=None if self.coords is None else self.coords[sl].mean(axis=0),
                       bass_classes=_mean(self.bass_classes, sl), timbre=_mean(self.timbre, sl),
                       perc_timbre=_mean(self.perc_timbre, sl), modulation=_mean(self.modulation, sl),
                       **self._pitch_at(sl))

    def _pitch_at(self, sl: slice) -> dict:
        if self.notes is None:
            return {}
        notes = self.notes[sl].mean(axis=0)
        sounding = self._has_notes[sl].any()
        bass = -1
        if sounding and notes.max() > 0:
            bass = MIDI_LOW + int(np.argmax(notes >= BASS_LEVEL * notes.max()))
        return {"energy": self.energy[sl].mean(axis=0), "notes": notes, "bass": bass,
                "register": float(self.register[sl].mean()) if sounding else float("nan")}


def _mean(values: np.ndarray | None, sl: slice) -> np.ndarray | None:
    return None if values is None else values[sl].mean(axis=0)


def timbre_envelope(mfcc: np.ndarray, n_bands: int) -> np.ndarray:
    """(n, n_bands) the spectral outline that MFCCs encode: their inverse DCT (type 2, orthonormal,
    as librosa computes them from the log-mel spectrum), without c0, the level, so in dB about each
    frame's mean level per mel band. The timbre measures drop c0 too; on the reference library this
    outline follows the mel spectrum minus its mean at a correlation of 0.98."""
    m = np.asarray(mfcc, np.float64)
    c = np.zeros((len(m), max(n_bands, m.shape[1])))
    c[:, 1:m.shape[1]] = m[:, 1:]
    return idct(c, type=2, norm="ortho", axis=1)[:, :n_bands].astype(np.float32)


def timbre_level(db: np.ndarray) -> np.ndarray:
    """An outline in dB as −1..1 of `TIMBRE_DB`."""
    return np.clip(np.asarray(db, float) / TIMBRE_DB, -1.0, 1.0)


def bass_level(shares: np.ndarray) -> np.ndarray:
    """The bass's pitch-class shares as 0..1 of `BASS_FULL`."""
    return np.clip(np.asarray(shares, float) / BASS_FULL, 0.0, 1.0)


def modulation_level(v: np.ndarray) -> np.ndarray:
    """Modulation log10 powers as 0..1 of `MOD_RANGE`."""
    lo, hi = MOD_RANGE
    return np.clip((np.asarray(v, float) - lo) / (hi - lo), 0.0, 1.0)


def chord_shape(values: np.ndarray, level: float = CHORD_LEVEL) -> list[int]:
    """The pitch classes (C = 0 … B = 11, ascending) at least `level` of the strongest: the corners of
    the chord's polygon on the chromatic circle (none when nothing sounds). A chord's shape does not
    change when it is transposed, only turns: every major triad is the same triangle."""
    v = np.asarray(values, float)
    top = float(v.max()) if len(v) else 0.0
    if top <= 1e-6:
        return []
    return [int(i) for i in np.flatnonzero(v >= level * top)]


def groove_targets(wheel, t: float) -> tuple[np.ndarray, float]:
    """The groove meter at song time `t` from the song's rhythm wheel (`analysis.rhythm_wheel`):
    (L · 8 strengths 0..1, the hand's angle in radians clockwise from twelve o'clock). Each place of the
    group shows the beat that last filled it: the places the playhead has passed in the current group
    show this group's beats, those still to come the group before's. A step is drawn centred on its place,
    so it fills in as the hand enters it, half a step ahead."""
    from .rhythm_wheel import STEPS

    L = wheel.group
    out = np.zeros(L * STEPS)
    if not len(wheel.times):
        return out, 0.0
    b0 = wheel.beat_of(t)
    frac = float(np.clip((t - wheel.times[b0]) / max(float(wheel.durations[b0]), 1e-6), 0.0, 1.0))
    k0 = int(frac * STEPS + 0.5)                    # the step under the hand
    if k0 == STEPS:
        b0, k0 = (b0 + 1, 0) if b0 + 1 < len(wheel.times) else (b0, STEPS - 1)
    q0 = int(wheel.place[b0])
    near = np.arange(max(0, b0 - 4 * L), b0 + 1)    # a bar cut short leaves places to an earlier group
    for q in range(L):
        at = near[wheel.place[near] == q]
        if not len(at):
            continue
        for k in range(STEPS):
            last = at[-1] if q != q0 or k <= k0 else at[-2] if len(at) > 1 else -1
            if last >= 0:
                out[q * STEPS + k] = wheel.strength[last, k]
    return out, wheel.hand(t)


def spectrum_level(db: np.ndarray) -> np.ndarray:
    lo, hi = SPECTRUM_DB
    return np.clip((db - lo) / (hi - lo), 0.0, 1.0)


def chroma_vector(chroma: np.ndarray) -> tuple[float, float]:
    """(angle in fifths steps 0..12, strength 0..1) of the chroma's mean direction on the circle of
    fifths: points at the tonal centre of what sounds, short when every pitch class sounds alike."""
    w = np.asarray(chroma, dtype=float)[FIFTHS]
    ang = 2 * np.pi * np.arange(12) / 12
    z = (w * np.exp(1j * ang)).sum() / max(w.sum(), 1e-9)
    return float((np.angle(z) / (2 * np.pi) * 12) % 12), float(abs(z))


class Ballistics:
    """Meter motion for n values in 0..1 (or signed): rise in `rise` seconds, fall in `fall` seconds
    (exponential), and peak marks held for `hold` seconds, then falling at `drop` per second."""

    def __init__(self, n: int, rise: float = 0.01, fall: float = 0.3, hold: float = 1.0, drop: float = 0.6):
        self.rise, self.fall, self.hold, self.drop = rise, fall, hold, drop
        self.value = np.zeros(n)
        self.peak = np.zeros(n)
        self._held = np.zeros(n)

    def reset(self, values: np.ndarray | None = None) -> None:
        v = np.zeros_like(self.value) if values is None else np.nan_to_num(np.asarray(values, float))
        self.value, self.peak, self._held = v.copy(), v.copy(), np.zeros_like(v)

    def update(self, target: np.ndarray, dt: float) -> None:
        target = np.nan_to_num(np.asarray(target, dtype=float))
        if target.shape != self.value.shape:
            self.reset(target)
            return
        up = np.abs(target) > np.abs(self.value)
        tau = np.where(up, self.rise, self.fall)
        self.value += (target - self.value) * (1.0 - np.exp(-dt / tau))
        higher = np.abs(self.value) >= np.abs(self.peak)
        self.peak = np.where(higher, self.value, self.peak)
        self._held = np.where(higher, 0.0, self._held + dt)
        falling = ~higher & (self._held > self.hold)
        step = np.sign(self.peak) * self.drop * dt
        self.peak = np.where(falling & (np.abs(self.peak) - np.abs(step) > np.abs(self.value)),
                             self.peak - step, np.where(falling, self.value, self.peak))

    def settled(self, target: np.ndarray, eps: float = 1e-3) -> bool:
        target = np.nan_to_num(np.asarray(target, dtype=float))
        return target.shape == self.value.shape and bool(
            np.all(np.abs(self.value - target) < eps) and np.all(np.abs(self.peak - self.value) < eps))
