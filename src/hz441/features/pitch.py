"""Pitch across octaves: energy per semitone and note estimates, from C1 to B7 (M14).

Chroma folds every octave into 12 pitch classes, and an STFT of 2048 points cannot separate
semitones below about 180 Hz. Here pitch is measured on a semitone grid over 7 octaves:

1. **Variable-Q transform** (`librosa.vqt`, ERB-like bandwidths) from C1 (32.7 Hz) to B7
   (3.95 kHz), 3 bins a semitone, tuned to the song (`librosa.estimate_tuning`), on the frames of
   the other features. Constant-Q windows would be ~1.6 s long at C1; the variable-Q shortens the
   low ones, so the bass stays sharp in time.
2. **Energy** (`pitch` group): the power of each semitone (its three bins), in dB (as the mel
   spectrum: absolute reference, floor −100 dB). What sounds, overtones included.
3. **Notes** (`notes` group): the notes that would explain what sounds.
   - The harmonic part of the VQT, so drum hits do not become notes: harmonic–percussive
     separation by median filtering (in time for the harmonic part, across frequency for the
     percussive one), its mask computed per semitone and applied to the three bins of each (three
     times faster than on the fine bins, with nearly the same notes).
   - The magnitude with the broadband background removed (a running mean over 1½ octaves
     subtracted, keeping the excess), so noise and the spectral tilt do not become notes either.
     Linear, not compressed: a log level flattens a note's overtones, which the templates then
     explain as extra notes an octave or a twelfth up (a third of the note's weight, against
     almost none on the linear level).
   - A non-negative fit of that to 84 note templates: partial h of a note lies 12·log₂h semitones
     above it with amplitude `DECAY`^(h−1). All frames at once by multiplicative updates, with a
     sparsity term (`SPARSITY` times the frame's level), which prefers a few notes to many faint
     ones.
   - A median over `SMOOTH` frames in time.
   The values are magnitudes above the background (0 = no note), so they follow loudness; show
   them through a square root, or normalise them (shares of a beat's notes, as the Pitch measure
   does).
4. **Chroma** folded from the notes (12 pitch classes, the strongest 1 in each frame): unlike
   `chroma_stft`, its bass is clean, and overtones (a note's fifth and third) do not count as
   pitch classes of their own.

Changing a parameter here changes stored features: bump `FeatureConfig.version`.
"""

from __future__ import annotations

from functools import lru_cache

import librosa
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

MIDI_LOW = 24               # C1
N_OCTAVES = 7
N_NOTES = 12 * N_OCTAVES    # 84 semitones, C1..B7
BINS = 3                    # VQT bins per semitone (the centre one is on the note)
PARTIALS = 12               # partials in a note template
DECAY = 0.6                 # amplitude of partial h: DECAY ** (h - 1)
BACKGROUND = 18             # semitones of the running mean removed as background
SPARSITY = 0.05             # L1 weight of the note fit, relative to the frame's level
ITERATIONS = 60             # multiplicative updates
SMOOTH = 5                  # frames of the median in time
HPSS_KERNEL = (17, 5)       # (time frames, semitones) of the median filters

NOTE_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def note_name(midi: float) -> str:
    """'A2', 'C♯4'… for a MIDI number (rounded)."""
    m = int(round(midi))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def note_labels() -> list[str]:
    """Names of the 84 notes, C1 … B7."""
    return [note_name(MIDI_LOW + k) for k in range(N_NOTES)]


def vqt(signal: np.ndarray, sr: int, hop: int, tuning: float = 0.0) -> np.ndarray:
    """(N_NOTES * BINS, n_frames) VQT magnitudes, the centre bin of each triple on the note.
    `tuning` is in fractions of a semitone (`estimate_tuning`); librosa reads it in fractions of
    one of its bins, so it is passed as `tuning * BINS`: the grid moves by the whole offset."""
    fmin = librosa.midi_to_hz(MIDI_LOW - 1 / BINS)          # so bin 1 of each triple is the note
    return np.abs(librosa.vqt(signal, sr=sr, hop_length=hop, fmin=fmin, n_bins=N_NOTES * BINS,
                              bins_per_octave=12 * BINS, gamma=None,
                              tuning=tuning * BINS)).astype(np.float32)


def semitone_db(C: np.ndarray) -> np.ndarray:
    """(N_NOTES, n) power per semitone in dB (absolute reference, floor −100)."""
    power = (C.astype(np.float64) ** 2).reshape(N_NOTES, BINS, -1).sum(axis=1)
    return np.maximum(10 * np.log10(np.maximum(power, 1e-10)), -100.0).astype(np.float32)


@lru_cache(maxsize=1)
def templates() -> np.ndarray:
    """(N_NOTES * BINS, N_NOTES) note templates on the fine grid, unit length."""
    nf = N_NOTES * BINS
    W = np.zeros((nf, N_NOTES))
    for k in range(N_NOTES):
        for h in range(1, PARTIALS + 1):
            pos = (k + 12 * np.log2(h)) * BINS + BINS // 2
            i = int(np.floor(pos))
            f = pos - i
            for j, a in ((i, 1 - f), (i + 1, f)):
                if 0 <= j < nf:
                    W[j, k] += a * DECAY ** (h - 1)
    return W / np.linalg.norm(W, axis=0, keepdims=True)


def _excess(C: np.ndarray) -> np.ndarray:
    """Magnitude minus its running mean over BACKGROUND semitones (≥ 0)."""
    L = C.astype(np.float64)
    return np.maximum(L - uniform_filter1d(L, size=BACKGROUND * BINS, axis=0, mode="nearest"), 0.0)


def notes(C: np.ndarray) -> np.ndarray:
    """(N_NOTES, n) note estimates from VQT magnitudes (see the module notes)."""
    semitones = np.sqrt((C.astype(np.float64) ** 2).reshape(N_NOTES, BINS, -1).sum(axis=1))
    mask, _ = librosa.decompose.hpss(semitones, kernel_size=HPSS_KERNEL, mask=True)
    V = _excess(C * np.repeat(mask, BINS, axis=0))
    W = templates()
    H = np.full((N_NOTES, V.shape[1]), 0.1)
    WtV, WtW = W.T @ V, W.T @ W
    penalty = SPARSITY * V.max(axis=0, keepdims=True) + 1e-12
    for _ in range(ITERATIONS):
        H *= WtV / (WtW @ H + penalty)
    if SMOOTH > 1:
        H = median_filter(H, size=(1, SMOOTH), mode="nearest")
    return H.astype(np.float32)


def fold(note_values: np.ndarray) -> np.ndarray:
    """(N_NOTES, n) → (12, n) chroma, the strongest pitch class 1 in each frame (0 where no note)."""
    c = note_values.reshape(N_OCTAVES, 12, -1).sum(axis=0)
    c = np.roll(c, MIDI_LOW % 12, axis=0)                   # row 0 = C (MIDI_LOW is a C: no change)
    return (c / np.maximum(c.max(axis=0, keepdims=True), 1e-9)).astype(np.float32)


def estimate_tuning(signal: np.ndarray, sr: int, power: np.ndarray | None = None) -> float:
    """The song's tuning, in fractions of a semitone (`power`: the STFT power, if computed already)."""
    if power is not None:
        return float(librosa.estimate_tuning(S=power, sr=sr, bins_per_octave=12))
    return float(librosa.estimate_tuning(y=signal, sr=sr, bins_per_octave=12))


def pitch_groups(signal: np.ndarray, sr: int, hop: int, power: np.ndarray | None = None,
                 tuning: float | None = None) -> dict[str, np.ndarray]:
    """Frame-level groups {"pitch": (84, n) dB, "notes": (84, n), "chroma": (12, n)}.
    `tuning`: the song's (an excerpt passes it: estimated on a few seconds it could differ);
    otherwise estimated, from `power` if given."""
    if tuning is None:
        tuning = estimate_tuning(signal, sr, power)
    C = vqt(signal, sr, hop, tuning)
    n = notes(C)
    return {"pitch": semitone_db(C), "notes": n, "chroma": fold(n)}


# --- measures from the notes (rows = beats or frames, columns = the 84 notes) ----------------------

BASS_TOP = 48               # C3: notes below it are the bass (C1–B2)
DEFINED = 0.02              # a row has notes if their total is at least this share of the song's 90th percentile
DEFAULT_REGISTER = 60.0     # C4, for a song without any notes
NOTE_FLOOR = 0.1            # register and spread ignore notes weaker than this share of the row's strongest


def notes_level(notes: np.ndarray) -> float:
    """The song's level of notes: the 90th percentile of the rows' totals (see `DEFINED`)."""
    total = np.asarray(notes, dtype=np.float64).sum(axis=1)
    return float(np.percentile(total, 90)) if len(total) else 0.0


def _defined(notes: np.ndarray, level: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(total per row, rows that have notes). `level`: the song's (`notes_level`), when the rows are
    only part of it (an excerpt); otherwise taken from the rows."""
    total = np.asarray(notes, dtype=np.float64).sum(axis=1)
    if not len(total):
        return total, np.zeros(0, bool)
    if level is None or not np.isfinite(level):
        level = float(np.percentile(total, 90))
    return total, total > max(DEFINED * level, 1e-12)


def has_notes(notes: np.ndarray, level: float | None = None) -> np.ndarray:
    """(n,) bool: the rows with notes (their total at least `DEFINED` of the song's 90th percentile)."""
    return _defined(notes, level)[1]


def _fill(values: np.ndarray, ok: np.ndarray, default: float, fill: float | None = None) -> np.ndarray:
    """Rows without notes take `fill` (the song's median, for an excerpt), else the median of the
    others (or `default`)."""
    out = values.copy()
    if fill is not None and np.isfinite(fill):
        out[~ok] = fill
    else:
        out[~ok] = np.median(values[ok]) if ok.any() else default
    return out


def _clear(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The notes without the faint ones (below NOTE_FLOOR of the row's strongest), and their totals:
    the fit leaves a few percent here and there, which would pull a lone note's register upwards."""
    n = np.where(n >= NOTE_FLOOR * n.max(axis=1, keepdims=True, initial=0.0), n, 0.0)
    return n, n.sum(axis=1)


def _register_spread(notes: np.ndarray, level: float | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(register, spread, rows with notes), unfilled."""
    n = np.asarray(notes, dtype=np.float64)
    _, ok = _defined(n, level)
    n, total = _clear(n)
    midi = MIDI_LOW + np.arange(n.shape[1])
    r = (n @ midi) / np.maximum(total, 1e-12)
    var = (n @ midi ** 2) / np.maximum(total, 1e-12) - r ** 2
    return r, np.sqrt(np.maximum(var, 0.0)), ok


def register(notes: np.ndarray, level: float | None = None, fill: float | None = None) -> np.ndarray:
    """(n, 1) mean pitch of the notes (MIDI number, each note weighted by its magnitude); rows without
    notes take the song's median, so that drum breaks or noise do not jump to an arbitrary pitch."""
    r, _, ok = _register_spread(notes, level)
    return _fill(r, ok, DEFAULT_REGISTER, fill)[:, None].astype(np.float32)


def spread(notes: np.ndarray, level: float | None = None, fill: float | None = None) -> np.ndarray:
    """(n, 1) standard deviation of the notes' pitch around the register, in semitones."""
    _, sd, ok = _register_spread(notes, level)
    return _fill(sd, ok, 0.0, fill)[:, None].astype(np.float32)


def song_stats(notes: np.ndarray, pitch_db: np.ndarray, tuning: float) -> dict[str, float]:
    """What an excerpt of a song needs from the whole song to be analysed exactly as the whole song
    would be, frame by frame (rows = frames): its tuning, its level of notes, the register and spread
    that rows without notes take, and the tops the meters scale energy and notes to."""
    level = notes_level(notes)
    r, sd, ok = _register_spread(notes, level)
    return {
        "tuning": float(tuning),
        "notes_level": level,
        "register_fill": float(np.median(r[ok])) if ok.any() else DEFAULT_REGISTER,
        "spread_fill": float(np.median(sd[ok])) if ok.any() else 0.0,
        "pitch_top": float(np.percentile(pitch_db, 99.5)) if pitch_db.size else 0.0,
        "notes_top": float(np.percentile(np.sqrt(np.maximum(notes, 0)), 99.5)) if notes.size else 0.0,
    }


def shares(notes: np.ndarray, level: float | None = None) -> np.ndarray:
    """(n, 84) the square root of each note's share of the row's notes (0 where there are none):
    on this scale Euclidean distance is the Hellinger distance between two rows' note
    distributions, and a few strong notes do not swamp the others."""
    n = np.maximum(np.asarray(notes, dtype=np.float64), 0.0)
    total, ok = _defined(n, level)
    out = np.sqrt(n / np.maximum(total, 1e-12)[:, None])
    out[~ok] = 0.0
    return out.astype(np.float32)


# The Tonnetz (Harte, Sandler & Gasser 2006; librosa's radii): each pitch class l on three circles,
# fifths (angle 7πl/6, radius 1), minor thirds (3πl/2, radius 1) and major thirds (2πl/3, radius 0.5).
_L = np.arange(12)
TONNETZ_BASIS = np.vstack([np.cos(_L * 7 * np.pi / 6), np.sin(_L * 7 * np.pi / 6),
                           np.cos(_L * 3 * np.pi / 2), np.sin(_L * 3 * np.pi / 2),
                           0.5 * np.cos(_L * 2 * np.pi / 3), 0.5 * np.sin(_L * 2 * np.pi / 3)]).T   # (12, 6)


def pitch_classes(notes: np.ndarray, level: float | None = None) -> np.ndarray:
    """(n, 12) each row's notes folded into one octave, as shares of the row's notes (column 0 = C,
    each row summing to 1); 0 where there are no notes."""
    n = np.maximum(np.asarray(notes, dtype=np.float64), 0.0)
    total, ok = _defined(n, level)
    classes = n.reshape(len(n), -1, 12).sum(axis=1) if len(n) else np.zeros((0, 12))
    classes = np.roll(classes, MIDI_LOW % 12, axis=1)        # column 0 = C
    out = classes / np.maximum(total, 1e-12)[:, None]
    out[~ok] = 0.0
    return out


def tonnetz(notes: np.ndarray, level: float | None = None) -> np.ndarray:
    """(n, 6) each row's pitch classes (its notes folded into one octave, as shares) on the circles of
    fifths, minor thirds and major thirds (x, y each); 0 where there are no notes. A single pitch
    class lies on each circle's rim; a chord or a scale lies inside, towards what its notes share."""
    return (pitch_classes(notes, level) @ TONNETZ_BASIS).astype(np.float32)


def harmonic_change(notes: np.ndarray, level: float | None = None, lag: int = 1) -> np.ndarray:
    """(n, 1) how far the Tonnetz moved from the previous row (per beat), or, per frame (`lag`: a beat
    in frames), between the beat ending at each frame and the beat before it (each the mean of its
    frames), so values per frame match the per-beat ones in scale. 0 at the start and next to rows
    without notes."""
    t = tonnetz(notes, level).astype(np.float64)
    ok = has_notes(notes, level)
    lag = max(int(lag), 1)
    if lag > 1:
        from scipy.ndimage import uniform_filter1d

        shift = (lag - 1) // 2          # a trailing mean: the beat ending at each frame
        t = uniform_filter1d(t, lag, axis=0, mode="nearest", origin=shift)
        ok = uniform_filter1d(ok.astype(np.float64), lag, mode="nearest", origin=shift) > 0.5
    out = np.zeros(len(t))
    if len(t) > lag:
        out[lag:] = np.linalg.norm(t[lag:] - t[:-lag], axis=1)
        out[lag:][~(ok[lag:] & ok[:-lag])] = 0.0
    return out[:, None].astype(np.float32)


def bass_classes(notes: np.ndarray, level: float | None = None) -> np.ndarray:
    """(n, 12) the bass's pitch classes (C … B): notes below C3 folded into one octave, as shares of
    all the row's notes, so they say both which pitch classes the bass plays and how much bass
    there is (0 where there are no notes)."""
    n = np.maximum(np.asarray(notes, dtype=np.float64), 0.0)
    total, ok = _defined(n, level)
    low = n[:, : BASS_TOP - MIDI_LOW]
    folded = low.reshape(len(n), -1, 12).sum(axis=1)
    out = folded / np.maximum(total, 1e-12)[:, None]
    out[~ok] = 0.0
    return out.astype(np.float32)
