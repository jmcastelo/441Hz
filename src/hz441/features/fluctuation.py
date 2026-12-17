"""How a song's sound moves within a bar or two: scaling exponents from detrended fluctuation analysis.

Loudness and brightness in music fluctuate as 1/f (Voss & Clarke 1975). **Detrended fluctuation
analysis** (DFA, order 1; Peng et al. 1994) measures how: for a series x₁ … x_N (here at the
analysis's frame rate, 43 frames a second), its profile Y(k) = Σ_{i ≤ k} (x_i − x̄) is cut into
windows of s frames, a straight line is fitted to each window and removed, and F(s) is the root
mean square of what is left, over all windows. F grows as s^α, and the **scaling exponent** α is
the slope of log F(s) against log s: about 0.5 for a level that varies at random from moment to
moment, 1 for 1/f, 1.5 for one that wanders slowly (a random walk).

Only the **short scales** are used, `DFA_SCALES`: 8 scales from 16 frames (0.37 s) to 86 (2 s).
M28's second spike (535 songs) found log F(s) to be two lines rather than one, the exponents below
2 s and above 4 s unrelated (ρ −0.01); over 0.37–2 s the exponent is the most reliable (a song's two
halves agree at ρ 0.66 for loudness, 0.75 for brightness) and the one the artist explains best
(η² 0.40 and 0.38), while the long scales alone are mostly noise. Below 0.37 s the 2 048-sample
analysis window, four hops long, smooths neighbouring frames and steepens the slope. The exponent
is high for smooth swells (Purcell's anthems, 1.5–1.6) and low for choppy, punchy songs (0.6).

Ten series (`SCALING_SERIES`), from the frames the analysis computes anyway, between the song's
first and last frame above the silence level (`SILENCE_DB`): loudness (frame RMS in dB, clipped at
the silence level), brightness (log₂ of the spectral centroid), noisiness (log₁₀ of the spectral
flatness), onset strength, the percussive part's loudness (clipped as the loudness), share and
onset strength, register and pitch spread (the mean and spread of the notes' pitch, in semitones,
held through frames without notes) and chroma change (one minus the cosine of consecutive frames'
chroma, held through frames without notes). The second spike found the level and texture series one
family (noisiness repeats brightness at ρ 0.91, the percussive loudness the loudness at 0.86), so
only loudness and brightness become song statistics; all ten are stored, so that a later choice
needs no second analysis. A song shorter than `MIN_FRAMES` audible frames, or a series that does
not vary, has no exponent (left out of the dictionary).
"""

from __future__ import annotations

import numpy as np

from .pitch import _register_spread

FRAME_RATE = 22050 / 512          # the analysis's frames a second (config defaults)
DFA_SCALES = np.unique(np.round(np.geomspace(16, 86, 8)).astype(int))     # frames: 0.37–2 s
MIN_FRAMES = 4 * int(DFA_SCALES[-1])        # at least four windows of the longest scale (8 s)
SILENCE_DB = -50.0                # the spaces' silence level (`embedding.model.DEFAULT_SILENCE_DB`)
SCALING_SERIES = ("loudness", "brightness", "noisiness", "onset", "perc_loudness", "perc_share",
                  "perc_onset", "register", "pitch_spread", "chroma_change")
SCALING_LABELS = {"loudness": "loudness", "brightness": "brightness", "noisiness": "noisiness",
                  "onset": "onset strength", "perc_loudness": "percussive loudness",
                  "perc_share": "percussive share", "perc_onset": "percussive onsets", "register": "register",
                  "pitch_spread": "pitch spread", "chroma_change": "chroma change"}


def dfa(x: np.ndarray, scales: np.ndarray = DFA_SCALES) -> float:
    """The DFA (order 1) scaling exponent of a series over `scales` (window lengths, in samples);
    NaN when it is shorter than four of the longest windows or does not vary."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    scales = np.asarray(scales, int)
    n = len(x)
    if n < 4 * scales.max():
        return float("nan")
    y = np.cumsum(x - x.mean())
    f = np.empty(len(scales))
    for j, s in enumerate(scales):
        w = y[: (n // s) * s].reshape(-1, s)
        t = np.arange(s) - (s - 1) / 2
        centred = w - w.mean(axis=1, keepdims=True)
        slope = centred @ t / (t @ t)
        resid = centred - slope[:, None] * t[None, :]
        f[j] = np.sqrt(np.mean(resid ** 2))
    ok = f > 1e-12
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(scales[ok]), np.log(f[ok]), 1)[0])


def _db(v: np.ndarray) -> np.ndarray:
    return np.maximum(20 * np.log10(np.maximum(v, 1e-5)), SILENCE_DB)


def _held(values: np.ndarray, ok: np.ndarray) -> np.ndarray | None:
    """Rows without notes hold the last row with notes (the first ones the first such row); None
    when no row has notes."""
    if not ok.any():
        return None
    idx = np.where(ok, np.arange(len(ok)), -1)
    idx = np.maximum.accumulate(idx)
    idx[idx < 0] = int(np.flatnonzero(ok)[0])
    return values[idx]


def scaling_series(frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The ten series from the analysis's frame groups ({name: (d, n_frames)}), between the first and
    the last frame above the silence level; series without notes to follow are left out."""
    loud = 20 * np.log10(np.maximum(frames["rms"][0].astype(np.float64), 1e-5))
    audible = np.flatnonzero(loud >= SILENCE_DB)
    if not len(audible):
        return {}
    a, b = int(audible[0]), int(audible[-1]) + 1

    def row(name):
        return frames[name][0, a:b].astype(np.float64)

    out = {
        "loudness": _db(row("rms")),
        "brightness": np.log2(np.maximum(row("centroid"), 20.0)),
        "noisiness": np.log10(np.maximum(row("flatness"), 1e-6)),
        "onset": row("onset"),
        "perc_loudness": _db(row("p_rms")),
        "perc_share": row("p_share"),
        "perc_onset": row("p_onset"),
    }
    notes = frames["notes"][:, a:b].T
    reg, sd, ok = _register_spread(notes)
    for name, values in (("register", reg), ("pitch_spread", sd)):
        held = _held(values, ok)
        if held is not None:
            out[name] = held
    chroma = _held(frames["chroma"][:, a:b].T.astype(np.float64), ok)
    if chroma is not None and len(chroma) > 1:
        norm = np.linalg.norm(chroma, axis=1)
        cos = (chroma[1:] * chroma[:-1]).sum(axis=1) / np.maximum(norm[1:] * norm[:-1], 1e-12)
        out["chroma_change"] = 1.0 - cos
    return out


def scaling_exponents(frames: dict[str, np.ndarray]) -> dict[str, float]:
    """{series: its short-scale DFA exponent} for the series that have one (see the module)."""
    out = {}
    for name, x in scaling_series(frames).items():
        alpha = dfa(x)
        if np.isfinite(alpha):
            out[name] = round(alpha, 4)
    return out
