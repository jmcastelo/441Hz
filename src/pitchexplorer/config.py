"""Global settings: where data lives and how features are extracted."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

AUDIO_EXTENSIONS = {".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".aiff", ".aif"}


def default_data_dir() -> Path:
    """Directory holding the catalog, cached features and fitted models.

    Override with the PITCHEXPLORER_DATA environment variable.
    """
    env = os.environ.get("PITCHEXPLORER_DATA")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))
    return Path(xdg) / "pitchexplorer"


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters of feature extraction.

    Every distinct configuration gets its own cache directory (see `key`), so changing a
    parameter never mixes incompatible features.
    """

    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 64
    fmin: float = 30.0
    fmax: float = 11000.0
    n_mfcc: int = 20
    # "beats": one segment per beat (tempo-invariant, falls back to "fixed" when no
    # reliable beat is found). "fixed": segments of `segment_seconds`.
    segmentation: str = "beats"
    segment_seconds: float = 0.5
    # Beats shorter than this are merged with the next one (very fast tempo estimates).
    min_segment_seconds: float = 0.2
    # Bump when the extracted feature set changes, so old caches are never mixed in.
    # 2: within-segment standard deviation of the scalar measures.
    # 3: pitch over octaves (pitch, notes) and chroma folded from the notes (features/pitch.py).
    # 4: the song-wide values of the per-frame analysis stored (`frame_song`: tuning, level of notes…).
    version: int = 4

    @property
    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]

    def to_dict(self) -> dict:
        return asdict(self)
