"""Frame-level analysis of one song (about 43 values a second), for timelines and meters.

The stored features are per beat. For a closer look at one song, its audio is analysed again per
frame with exactly the same feature code (`extract.frame_groups`), so every measure, and through a
space's fitted model every component, is also available per frame in the same units. The
within-beat variation measures (`*_var`) become a rolling standard deviation over about one beat.
Takes about a second per song; nothing is stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..config import FeatureConfig
from .extract import _STD_SCALES, frame_groups

FINE_MELS = 128     # bands of the detailed spectrogram (display only)


@dataclass
class FrameFeatures:
    """Same groups as TrackFeatures (name -> (n, d)), one row per frame."""
    frame_rate: float
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    duration: float = 0.0

    @property
    def n_frames(self) -> int:
        return len(self.groups["rms"])

    @property
    def times(self) -> np.ndarray:
        return (np.arange(self.n_frames) / self.frame_rate).astype(np.float32)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.groups[name]


def _rolling_std(x: np.ndarray, size: int) -> np.ndarray:
    """Standard deviation over a centred window of `size` frames, per column. x: (n, d)."""
    x = x.astype(np.float64)
    mean = uniform_filter1d(x, size, axis=0, mode="nearest")
    mean_sq = uniform_filter1d(x ** 2, size, axis=0, mode="nearest")
    return np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0)).astype(np.float32)


def frame_features(signal: np.ndarray, cfg: FeatureConfig, beat_seconds: float = 0.5,
                   fine_mels: int = FINE_MELS) -> FrameFeatures:
    """Per-frame feature groups of a decoded signal. `beat_seconds`: window of the `*_std` groups
    (the song's typical segment length, so values match the per-beat ones in scale)."""
    frame_rate = cfg.sample_rate / cfg.hop_length
    frames, _ = frame_groups(signal, cfg, fine_mels=fine_mels)
    groups = {name: v.T.astype(np.float32) for name, v in frames.items()}
    size = max(2, int(round(beat_seconds * frame_rate)))
    for name, scale in _STD_SCALES.items():
        groups[f"{name}_std"] = _rolling_std(scale(frames[name]).T, size)
    return FrameFeatures(frame_rate=frame_rate, groups=groups, duration=len(signal) / cfg.sample_rate)


def analyse_file(path: str, cfg: FeatureConfig, beat_seconds: float = 0.5) -> FrameFeatures:
    from ..audio import load_audio

    return frame_features(load_audio(path, cfg.sample_rate), cfg, beat_seconds)
