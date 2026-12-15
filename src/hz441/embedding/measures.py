"""Measures and spaces: which aspects of the sound define "sounding similar".

Every segment is described by a set of *measures* (spectral shape, harmony, pitch over octaves,
bass, timbre, eight scalar dynamics/texture values, the register and spread of the notes, harmonic
change, from the percussive part: the groove, its timbre, loudness, share and activity, and from the
modulation spectrum: the spectrum itself, its depth and its rate). A *space* is a PCA over any subset of measures; the columns of
all chosen measures are simply concatenated, standardised and weighted, then projected.

Weighting: measures belong to *blocks*, and every block present in a space gets the same total
variance. The vector measures are a block each; the eight dynamics/texture scalars share one
"dynamics" block, register and pitch spread a "register" block, harmonic change joins harmony's, and
the five percussive measures (groove, percussive timbre, loudness, share, activity) share one
"percussion" block, and the three of the modulation one "modulation" block. (Giving each scalar its own share
let four 1-number measures dominate PC1–PC3.)
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from ..features import pitch
from ..features.extract import MOD_BANDS, MOD_RATES, TrackFeatures


@dataclass(frozen=True)
class Measure:
    name: str
    label: str
    source: str                                    # stored feature group it is computed from
    transform: Callable[[np.ndarray], np.ndarray]  # stored group (n, d) -> measure (n, d')
    block: str                                     # weighting block
    scalar: bool = False                           # one number per segment (usable as an axis)


def _db(v: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(v, 1e-5))


def _same(v: np.ndarray) -> np.ndarray:
    return v


# The modulation spectrum (features v7): 6 bands × 5 rates (`extract.MOD_BANDS`, `MOD_RATES`), log10
# power of the modulation depth. Depth and rate are read in the three middle bands (400 Hz–6 kHz),
# where voices and most instruments are; the bass and the treble stay in the spectrum.
_MOD_BANDS, _MOD_RATES = len(MOD_BANDS) - 1, len(MOD_RATES) - 1
_MOD_MID = slice(2, 5)
_MOD_OCTAVES = np.log2(np.sqrt(np.array(MOD_RATES[:-1]) * np.array(MOD_RATES[1:])))   # rate bands' centres


def _mod_power(v: np.ndarray) -> np.ndarray:
    return 10.0 ** v.reshape(len(v), _MOD_BANDS, _MOD_RATES)[:, _MOD_MID].astype(np.float64)


def modulation_depth(v: np.ndarray) -> np.ndarray:
    """How much the sound flickers: log10 of the rms modulation depth in the middle bands (rates to
    48 Hz, the bands' power averaged): a 50 % sinusoidal tremolo in all three reads −0.45 (an rms
    depth of 35 %), about −2.15 is the floor (silence, a steady tone)."""
    return (0.5 * np.log10(_mod_power(v).sum(axis=-1).mean(axis=1)))[:, None]


def modulation_rate(v: np.ndarray) -> np.ndarray:
    """How fast it flickers: the centre of mass of the modulation power over the rate bands, in
    octaves (log2 Hz, as brightness), averaged over the middle bands. With no modulation the floor is
    flat, so the rate reads the middle of the range (about 8.5 Hz)."""
    p = _mod_power(v)
    return ((p * _MOD_OCTAVES).sum(axis=-1) / p.sum(axis=-1)).mean(axis=1)[:, None]


_MEASURES = [
    Measure("spectrum", "Spectral shape", "mel", lambda v: v - v.mean(axis=1, keepdims=True), "spectrum"),
    Measure("harmony", "Harmony (chroma)", "chroma", _same, "harmony"),
    Measure("pitch", "Pitch (notes over octaves)", "notes", pitch.shares, "pitch"),
    Measure("bass", "Bass (pitch classes)", "notes", pitch.bass_classes, "bass"),
    Measure("timbre", "Timbre (MFCC)", "mfcc", lambda v: v[:, 1:], "timbre"),  # c0 ≈ loudness
    Measure("loudness", "Loudness (dB)", "rms", _db, "dynamics", True),
    Measure("brightness", "Brightness", "centroid", lambda v: np.log2(np.maximum(v, 20.0)), "dynamics", True),
    Measure("noisiness", "Noisiness", "flatness", lambda v: np.log10(np.maximum(v, 1e-6)), "dynamics", True),
    Measure("onset", "Rhythmic activity", "onset", _same, "dynamics", True),
    Measure("loudness_var", "Loudness variation", "rms_std", _same, "dynamics", True),
    Measure("brightness_var", "Brightness variation", "centroid_std", _same, "dynamics", True),
    Measure("noisiness_var", "Noisiness variation", "flatness_std", _same, "dynamics", True),
    Measure("onset_var", "Rhythmic variation", "onset_std", _same, "dynamics", True),
    Measure("register", "Register (note)", "notes", pitch.register, "register", True),
    Measure("pitch_spread", "Pitch spread (semitones)", "notes", pitch.spread, "register", True),
    # Part of harmony's block (so of "all"), but not of the harmony space, which already holds it (How it works, Measures).
    Measure("harmonic_change", "Harmonic change", "notes", pitch.harmonic_change, "harmony", True),
    # From the harmonic–percussive separation (features v5): one block, so in "all" the drums weigh as
    # much as the dynamics; walks and the shadow also add them to a space's coordinates (their groove
    # share).
    Measure("groove", "Groove (rhythm in the beat)", "groove", _same, "percussion"),
    Measure("perc_timbre", "Percussive timbre (MFCC)", "p_mfcc", lambda v: v[:, 1:], "percussion"),
    Measure("perc_loudness", "Percussive loudness (dB)", "p_rms", _db, "percussion", True),
    Measure("perc_share", "Percussive share", "p_share", _same, "percussion", True),
    Measure("perc_onset", "Percussive activity", "p_onset", _same, "percussion", True),
    # From the modulation spectrum (features v7): one block, as the percussive measures.
    Measure("modulation", "Modulation (bands × rates)", "modulation", _same, "modulation"),
    Measure("mod_depth", "Modulation depth", "modulation", modulation_depth, "modulation", True),
    Measure("mod_rate", "Modulation rate", "modulation", modulation_rate, "modulation", True),
]
MEASURES: dict[str, Measure] = {m.name: m for m in _MEASURES}
SCALARS: tuple[str, ...] = tuple(m.name for m in _MEASURES if m.scalar)
VECTORS: tuple[str, ...] = tuple(m.name for m in _MEASURES if not m.scalar)
DYNAMICS: tuple[str, ...] = tuple(m.name for m in _MEASURES if m.block == "dynamics")
PITCH: tuple[str, ...] = ("pitch", "bass", "register", "pitch_spread")
PERCUSSIVE: tuple[str, ...] = ("groove", "perc_timbre", "perc_loudness", "perc_share", "perc_onset")
MODULATION: tuple[str, ...] = ("modulation", "mod_depth", "mod_rate")

# Built automatically by "fit": the combined space (every measure), harmony, timbre, spectrum, pitch
# (notes, bass, register and spread), the dynamics block, the percussion block and the modulation block.
STANDARD_SPACES: dict[str, tuple[str, ...]] = {
    "all": tuple(MEASURES),
    "harmony": ("harmony",),
    "timbre": ("timbre",),
    "spectrum": ("spectrum",),
    "pitch": PITCH,
    "dynamics": DYNAMICS,
    "percussion": PERCUSSIVE,
    "modulation": MODULATION,
}


def check(measures: Iterable[str]) -> tuple[str, ...]:
    """Validate and canonicalise (registry order, no duplicates) a list of measure names."""
    chosen = set(measures)
    unknown = chosen - set(MEASURES)
    if unknown:
        raise ValueError(f"unknown measures {sorted(unknown)}; choose from {list(MEASURES)}")
    if not chosen:
        raise ValueError("a space needs at least one measure")
    return tuple(m for m in MEASURES if m in chosen)


def measure_width(name: str, cfg) -> int:
    """How many numbers a measure contributes per segment (its columns in a space), for the
    feature configuration `cfg`: its transform applied to one row of its stored group."""
    from ..features.extract import group_width

    m = MEASURES[name]
    row = np.ones((2, group_width(m.source, cfg)), dtype=np.float32)
    with np.errstate(all="ignore"):
        return int(m.transform(row).shape[1])


def required_groups(measures: Iterable[str]) -> tuple[str, ...]:
    """Stored feature groups needed to compute `measures` (plus rms, for silence detection)."""
    return tuple(sorted({MEASURES[m].source for m in measures} | {"rms"}))


# What the measures from the notes take from the whole song when reading frames (`FrameFeatures.song`):
# the level of notes (which rows have notes) and the value rows without notes take.
_SONG_FILL = {"register": "register_fill", "pitch_spread": "spread_fill"}


def measure_values(feats: TrackFeatures, name: str) -> np.ndarray:
    m = MEASURES[name]
    song = getattr(feats, "song", None)            # per-frame analyses carry the song's values
    if song and m.source == "notes":
        kw = {"level": song.get("notes_level")}
        if name in _SONG_FILL:
            kw["fill"] = song.get(_SONG_FILL[name])
        if name == "harmonic_change":     # per frame: from one beat to the next, as per beat
            kw["lag"] = max(1, int(round(getattr(feats, "beat_seconds", 0.5) * feats.frame_rate)))
        return m.transform(feats[m.source], **kw).astype(np.float32)
    return m.transform(feats[m.source]).astype(np.float32)


def percussive_block(feats: TrackFeatures) -> np.ndarray:
    """Per segment, the percussive measures side by side (groove 8, timbre 12, loudness, share,
    activity: `PERCUSSIVE_COLUMNS`), raw: what walks and the shadow add to a space's coordinates."""
    return np.hstack([measure_values(feats, m) for m in PERCUSSIVE]).astype(np.float32)


PERCUSSIVE_GROUPS: tuple[str, ...] = tuple(MEASURES[m].source for m in PERCUSSIVE)
PERCUSSIVE_COLUMNS = 8 + 12 + 3


def loudness_db(feats: TrackFeatures) -> np.ndarray:
    return _db(feats["rms"][:, 0])


def space_matrix(feats: TrackFeatures, measures: tuple[str, ...]) -> np.ndarray:
    return np.hstack([measure_values(feats, m) for m in measures]).astype(np.float32)


def column_measures(feats: TrackFeatures, measures: tuple[str, ...]) -> np.ndarray:
    """Index (into `measures`) of the measure owning each column of `space_matrix`."""
    return np.concatenate([np.full(measure_values(feats, m).shape[1], i)
                           for i, m in enumerate(measures)])


def space_weights(feats: TrackFeatures, measures: tuple[str, ...]) -> np.ndarray:
    """Column weights giving every block equal total variance after standardisation."""
    cols = column_measures(feats, measures)
    blocks = np.array([MEASURES[measures[i]].block for i in cols])
    weights = np.empty(len(cols), dtype=np.float32)
    for b in np.unique(blocks):
        mask = blocks == b
        weights[mask] = 1.0 / np.sqrt(mask.sum())
    return weights
