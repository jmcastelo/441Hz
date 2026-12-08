"""Feature views: which feature groups define "sounding similar".

A view turns a track's stored feature groups into one matrix (n_segments, d). Different
views give different spaces: harmonic (chroma), timbral (mfcc), spectral (mel)...
Each view also returns per-column weights so that, after standardisation, every group
contributes equally regardless of how many columns it has.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..features.extract import TrackFeatures


def _mel_shape(f: TrackFeatures) -> np.ndarray:
    mel = f["mel"]
    return mel - mel.mean(axis=1, keepdims=True)  # spectral shape, loudness removed


def _mfcc(f: TrackFeatures) -> np.ndarray:
    return f["mfcc"][:, 1:]  # drop c0, which mostly encodes loudness


def _rms_db(f: TrackFeatures) -> np.ndarray:
    return 20 * np.log10(np.maximum(f["rms"], 1e-5))


def _log_centroid(f: TrackFeatures) -> np.ndarray:
    return np.log2(np.maximum(f["centroid"], 20.0))


def _log_flatness(f: TrackFeatures) -> np.ndarray:
    return np.log10(np.maximum(f["flatness"], 1e-6))


GROUP_TRANSFORMS: dict[str, Callable[[TrackFeatures], np.ndarray]] = {
    "mel": lambda f: f["mel"],
    "mel_shape": _mel_shape,
    "chroma": lambda f: f["chroma"],
    "mfcc": _mfcc,
    "loudness": _rms_db,
    "brightness": _log_centroid,
    "noisiness": _log_flatness,
    "onset": lambda f: f["onset"],
}

VIEWS: dict[str, tuple[str, ...]] = {
    "spectrum": ("mel",),
    "shape": ("mel_shape",),
    "harmony": ("chroma",),
    "timbre": ("mfcc", "brightness", "noisiness"),
    "all": ("mel_shape", "chroma", "mfcc", "loudness", "brightness", "noisiness", "onset"),
}

# Feature groups that must be loaded from disk for each derived group.
_SOURCES = {"mel": "mel", "mel_shape": "mel", "chroma": "chroma", "mfcc": "mfcc",
            "loudness": "rms", "brightness": "centroid", "noisiness": "flatness", "onset": "onset"}


def required_groups(view: str) -> tuple[str, ...]:
    return tuple(sorted({_SOURCES[g] for g in VIEWS[view]}))


def view_matrix(feats: TrackFeatures, view: str) -> np.ndarray:
    parts = [GROUP_TRANSFORMS[g](feats) for g in VIEWS[view]]
    return np.hstack(parts).astype(np.float32)


def view_weights(feats: TrackFeatures, view: str) -> np.ndarray:
    """Column weights giving each group equal total variance after standardisation."""
    weights = []
    for g in VIEWS[view]:
        d = GROUP_TRANSFORMS[g](feats).shape[1]
        weights.append(np.full(d, 1.0 / np.sqrt(d), dtype=np.float32))
    return np.concatenate(weights)
